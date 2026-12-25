from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoConfig
from transformers.activations import ACT2FN

from edama_ft.compact_moe import (
    FP32_STRICT_SUFFIXES,
    _apply_hub_kernels_if_cuda,
    _estimate_non_expert_bytes,
    _estimate_per_moe_layer_bytes,
    _iter_safetensors_sequential,
    _list_checkpoint_shards,
    _set_nested_tensor,
    dequantize_int4_per_group,
)
from edama_ft.device_utils import (
    accelerator_budget_gib,
    default_accelerator_device,
    empty_accelerator_cache,
    is_gpu_device,
)
from edama_ft.mps_int4_kernel import mps_int4_moe_forward

W4A8_EXPERT_BUF_RE = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mixer\.experts\.(?P<buf>up_packed|up_scales|down_packed|down_scales)$"
)
_CLIP_RATIOS: tuple[float, ...] = tuple(0.75 + 0.025 * i for i in range(11))


@dataclass(frozen=True)
class W4A8QuantSpec:
    format_version: str = "edama_w4a8_g64_v1"
    weight_bits: int = 4
    activation_bits: int = 8
    group_size: int = 64
    activation_scheme: str = "dynamic_fp8_e4m3_or_int8"
    quantized_modules: str = "routed_moe_experts"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_importance(
    importance: torch.Tensor | None,
    weight_shape: tuple[int, ...],
    n_groups: int,
    group_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    if importance is None:
        return None
    in_dim = weight_shape[-1]
    imp = importance.to(device=device, dtype=torch.float32)
    if imp.ndim == 1 and imp.shape[0] == in_dim:
        imp = imp.reshape((1,) * (len(weight_shape) - 1) + (in_dim,)).expand(weight_shape)
    elif imp.ndim == 2 and len(weight_shape) == 3 and imp.shape == (weight_shape[0], in_dim):
        imp = imp.unsqueeze(1).expand(weight_shape)
    elif (
        imp.ndim == 3
        and len(weight_shape) == 3
        and imp.shape[0] == weight_shape[0]
        and imp.shape[1] == 1
        and imp.shape[2] == in_dim
    ):
        imp = imp.expand(weight_shape)
    elif imp.shape != weight_shape:
        raise ValueError(f"Incompatible importance shape {tuple(imp.shape)} for weight shape {weight_shape}")
    return imp.reshape(-1, n_groups, group_size)


@torch.no_grad()
def _solve_int4_chunk(
    weight: torch.Tensor,
    importance: torch.Tensor | None,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    dev = weight.device
    leading = tuple(int(d) for d in weight.shape[:-1])
    in_dim = int(weight.shape[-1])
    n_groups = in_dim // group_size

    w = weight.float().reshape(-1, n_groups, group_size)
    sigma2 = w.square().mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    imp = _normalize_importance(importance, tuple(weight.shape), n_groups, group_size, dev)
    if imp is None:
        a = torch.sqrt(sigma2 + w.square()).clamp(min=1e-12)
    else:
        a = (imp.clamp(min=0.0) * torch.sqrt(sigma2 + w.square())).clamp(min=1e-12)

    amax = w.abs().amax(dim=-1, keepdim=True)
    best_err = torch.full(amax.shape[:-1], float("inf"), dtype=torch.float32, device=dev)
    best_d = torch.zeros(amax.shape[:-1], dtype=torch.float32, device=dev)

    for alpha in _CLIP_RATIOS:
        d_cand = (amax * alpha / 7.5).clamp(min=1e-8)
        q_cand = torch.round(w / d_cand).clamp(-8.0, 7.0)
        err = (a * (w - q_cand * d_cand).square()).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_d = torch.where(better, d_cand.squeeze(-1), best_d)

    all_zero = amax.squeeze(-1) == 0.0
    best_d = torch.where(all_zero, torch.zeros_like(best_d), best_d)
    scales = best_d.to(torch.bfloat16)
    s_f = scales.float()
    active = s_f > 0.0
    inv_s = torch.where(active, 1.0 / s_f.clamp(min=1e-8), torch.zeros_like(s_f))
    q_int = torch.where(
        active.unsqueeze(-1),
        torch.round(w * inv_s.unsqueeze(-1)).clamp(-8.0, 7.0).to(torch.int16),
        torch.zeros_like(w, dtype=torch.int16),
    )
    u = (q_int + 8).to(torch.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()

    w_hat = q_int.float() * s_f.unsqueeze(-1)
    diff2 = (w - w_hat).square()
    return (
        packed.reshape(*leading, n_groups, group_size // 2),
        scales.reshape(*leading, n_groups).contiguous(),
        {
            "total_elements": float(w.numel()),
            "sum_w2": float(w.square().sum(dtype=torch.float64).item()),
            "sum_err2": float(diff2.sum(dtype=torch.float64).item()),
            "sum_aw2": float((a * w.square()).sum(dtype=torch.float64).item()),
            "sum_aerr2": float((a * diff2).sum(dtype=torch.float64).item()),
        },
    )


def solve_optimal_int4_group64(
    weight: torch.Tensor,
    importance: torch.Tensor | None = None,
    group_size: int = 64,
    chunk_experts: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    if group_size != 64:
        raise ValueError(f"W4A8 layout requires group_size=64, got {group_size}")
    in_dim = int(weight.shape[-1])
    if in_dim % group_size != 0:
        raise ValueError(f"Last dimension {in_dim} is not divisible by group_size={group_size}")

    n_groups = in_dim // group_size
    leading = tuple(int(d) for d in weight.shape[:-1])
    out_packed = torch.empty((*leading, n_groups, group_size // 2), dtype=torch.uint8, device="cpu")
    out_scales = torch.empty((*leading, n_groups), dtype=torch.bfloat16, device="cpu")

    is_3d = weight.ndim == 3
    total_outer = int(weight.shape[0]) if is_3d else 1
    step = max(1, min(chunk_experts, total_outer)) if is_3d else 1

    total_elems = 0
    sum_w2 = 0.0
    sum_err2 = 0.0
    sum_aw2 = 0.0
    sum_aerr2 = 0.0

    for start in range(0, total_outer, step):
        end = min(start + step, total_outer)
        w_slice = weight[start:end] if is_3d else weight
        imp_slice = None
        if importance is not None:
            if is_3d and importance.ndim >= 2 and importance.shape[0] == weight.shape[0]:
                imp_slice = importance[start:end]
            else:
                imp_slice = importance
        p_c, s_c, st_c = _solve_int4_chunk(w_slice, imp_slice, group_size)
        if is_3d:
            out_packed[start:end].copy_(p_c.cpu())
            out_scales[start:end].copy_(s_c.cpu())
        else:
            out_packed.copy_(p_c.cpu())
            out_scales.copy_(s_c.cpu())
        total_elems += int(st_c["total_elements"])
        sum_w2 += st_c["sum_w2"]
        sum_err2 += st_c["sum_err2"]
        sum_aw2 += st_c["sum_aw2"]
        sum_aerr2 += st_c["sum_aerr2"]

    return (
        out_packed,
        out_scales,
        {
            "total_elements": float(total_elems),
            "rel_l2_error": (sum_err2 ** 0.5) / max(sum_w2 ** 0.5, 1e-12),
            "rel_weighted_l2_error": (sum_aerr2 ** 0.5) / max(sum_aw2 ** 0.5, 1e-12),
        },
    )


def _supports_fp8_tc(device: torch.device, n_dim: int, k_dim: int) -> bool:
    if device.type != "cuda":
        return False
    if n_dim % 16 != 0 or k_dim % 16 != 0:
        return False
    return torch.cuda.get_device_capability(device) >= (8, 9)


def w4a8_linear_forward(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    prefer_fp8_tc: bool = True,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, packed.shape[0]))
    w_deq = dequantize_int4_per_group(packed, scale, x.device, target_dtype=x.dtype)
    n_dim, k_dim = w_deq.shape
    if prefer_fp8_tc and _supports_fp8_tc(x.device, n_dim, k_dim):
        m_orig = int(x.shape[0])
        m_pad = max(16, ((m_orig + 15) // 16) * 16)
        x_pad = x if (m_pad == m_orig and x.is_contiguous()) else F.pad(x, (0, 0, 0, m_pad - m_orig)).contiguous()
        sa = (x_pad.abs().amax().float() / 448.0).clamp(min=1e-12)
        sb = (w_deq.abs().amax().float() / 448.0).clamp(min=1e-12)
        a_fp8 = (x_pad.float() / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        w_fp8 = (w_deq.float() / sb).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        # cublasLt requires row-major lhs and column-major rhs (achieved by transposing contiguous w_fp8).
        out_pad = torch._scaled_mm(a_fp8, w_fp8.t(), scale_a=sa, scale_b=sb, out_dtype=x.dtype)
        return out_pad[:m_orig]

    sx = (x.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
    x_q8 = torch.round(x.float() / sx).clamp(-127.0, 127.0)
    x_a8 = (x_q8 * sx).to(x.dtype)
    return F.linear(x_a8, w_deq)


class _W4A8ExpertMLPFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        current_state: torch.Tensor,
        up_packed_e: torch.Tensor,
        up_scale_e: torch.Tensor,
        down_packed_e: torch.Tensor,
        down_scale_e: torch.Tensor,
        act_fn,
        prefer_fp8_tc: bool,
    ) -> torch.Tensor:
        h = act_fn(w4a8_linear_forward(current_state, up_packed_e, up_scale_e, prefer_fp8_tc=prefer_fp8_tc))
        out = w4a8_linear_forward(h, down_packed_e, down_scale_e, prefer_fp8_tc=prefer_fp8_tc)
        ctx.save_for_backward(current_state, up_packed_e, up_scale_e, down_packed_e, down_scale_e)
        ctx.act_fn = act_fn
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        current_state, up_packed_e, up_scale_e, down_packed_e, down_scale_e = ctx.saved_tensors
        dev = current_state.device
        dt = current_state.dtype
        w_up = dequantize_int4_per_group(up_packed_e, up_scale_e, dev, target_dtype=dt)
        w_down = dequantize_int4_per_group(down_packed_e, down_scale_e, dev, target_dtype=dt)
        with torch.enable_grad():
            x = current_state.detach().requires_grad_(True)
            y = F.linear(ctx.act_fn(F.linear(x, w_up)), w_down)
            (grad_x,) = torch.autograd.grad(y, x, grad_out.to(dtype=y.dtype))
        del w_up, w_down, y
        return grad_x, None, None, None, None, None, None


class W4A8NemotronHExperts(nn.Module):
    # Buffer names intentionally omit 'up_proj'/'down_proj' so PEFT only adapts shared_experts.
    def __init__(
        self,
        config,
        group_size: int = 64,
        storage_device: torch.device | str = "cpu",
        pin_memory: bool = False,
        prefer_fp8_tc: bool = True,
    ) -> None:
        super().__init__()
        if group_size != 64:
            raise ValueError(f"W4A8NemotronHExperts requires group_size=64, got {group_size}")
        self.num_experts = int(config.n_routed_experts)
        self.input_dim = int(config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        if self.input_dim % 64 != 0 or self.intermediate_dim % 64 != 0:
            raise ValueError(f"Expert dims ({self.input_dim}, {self.intermediate_dim}) must divide by 64")
        self._is_relu2 = config.mlp_hidden_act == "relu2"
        self.act_fn = ACT2FN[config.mlp_hidden_act]
        self.group_size = 64
        self.prefer_fp8_tc = bool(prefer_fp8_tc)

        dev = torch.device(storage_device)
        use_pin = bool(pin_memory and dev.type == "cpu" and torch.cuda.is_available())

        def _alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            t = torch.empty(shape, dtype=dtype, device=dev)
            return t.pin_memory() if use_pin else t

        n_up_groups = self.input_dim // 64
        n_down_groups = self.intermediate_dim // 64
        self.register_buffer(
            "up_packed",
            _alloc((self.num_experts, self.intermediate_dim, n_up_groups, 32), torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "up_scales",
            _alloc((self.num_experts, self.intermediate_dim, n_up_groups), torch.bfloat16),
            persistent=True,
        )
        self.register_buffer(
            "down_packed",
            _alloc((self.num_experts, self.input_dim, n_down_groups, 32), torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "down_scales",
            _alloc((self.num_experts, self.input_dim, n_down_groups), torch.bfloat16),
            persistent=True,
        )
        self.storage_device_str = str(dev)
        self.is_pinned = use_pin

    def storage_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.up_packed, self.up_scales, self.down_packed, self.down_scales)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return torch.zeros_like(hidden_states)
        if (
            not (torch.is_grad_enabled() and hidden_states.requires_grad)
            and hidden_states.device.type == "mps"
            and self.up_packed.device.type == "mps"
        ):
            metal_out = mps_int4_moe_forward(
                hidden_states,
                top_k_index,
                top_k_weights,
                self.up_packed,
                self.up_scales,
                self.down_packed,
                self.down_scales,
                is_relu2=self._is_relu2,
                is_w4a8=True,
                act_fn=self.act_fn,
                num_experts=self.num_experts,
                input_dim=self.input_dim,
                intermediate_dim=self.intermediate_dim,
                group_size=64,
            )
            if metal_out is not None:
                return metal_out

        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for hit in expert_hit:
            e_idx = int(hit[0].item())
            if e_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e_idx])
            current_state = hidden_states[token_idx]
            expert_out = _W4A8ExpertMLPFn.apply(
                current_state,
                self.up_packed[e_idx],
                self.up_scales[e_idx],
                self.down_packed[e_idx],
                self.down_scales[e_idx],
                self.act_fn,
                self.prefer_fp8_tc,
            )
            weighted = expert_out * top_k_weights[token_idx, top_k_pos, None].to(expert_out.dtype)
            final_hidden_states.index_add_(0, token_idx, weighted.to(final_hidden_states.dtype))

        return final_hidden_states


def _resolve_model_dir(model_name_or_path: str) -> Path:
    path = Path(model_name_or_path)
    if path.is_dir():
        return path
    return Path(snapshot_download(repo_id=model_name_or_path, repo_type="model"))


def load_w4a8_edama_model(
    model_name_or_path: str,
    vram_budget_gib: float | None = None,
    headroom_gib: float = 3.5,
    device_index: int = 0,
    compute_device: str | torch.device | None = None,
    prefer_fp8_tc: bool = True,
):
    if compute_device is not None:
        target_dev = torch.device(compute_device)
    else:
        target_dev = default_accelerator_device(device_index)

    if target_dev.type == "cuda":
        if device_index != 0:
            raise RuntimeError(f"Only device_index=0 is permitted, got {device_index}.")
        from edama_ft.train_lora import enforce_single_gpu0

        enforce_single_gpu0()
        free_gib = torch.cuda.mem_get_info(device_index)[0] / (1024**3)
        effective_budget_gib = free_gib if vram_budget_gib is None else float(vram_budget_gib)
    elif target_dev.type == "mps":
        rec_gib = accelerator_budget_gib(target_dev, device_index)
        effective_budget_gib = rec_gib if vram_budget_gib is None else float(vram_budget_gib)
    else:
        effective_budget_gib = 15.0 if vram_budget_gib is None else float(vram_budget_gib)

    model_dir = _resolve_model_dir(model_name_or_path)
    quant_cfg_path = model_dir / "w4a8_quant_config.json"
    if not quant_cfg_path.is_file():
        raise FileNotFoundError(f"Missing w4a8_quant_config.json in {model_dir}")
    quant_cfg = json.loads(quant_cfg_path.read_text(encoding="utf-8"))
    if int(quant_cfg.get("weight_bits", 0)) != 4 or int(quant_cfg.get("activation_bits", 0)) != 8:
        raise ValueError(f"Unsupported w4a8_quant_config.json: {quant_cfg}")

    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    config._attn_implementation = "sdpa"
    config.use_cache = False

    use_hub_kernels = target_dev.type == "cuda" and (int(getattr(config, "mamba_num_heads", 0)) % 8 == 0)
    active_kernels = _apply_hub_kernels_if_cuda(target_dev) if use_hub_kernels else {}

    from transformers import NemotronHForCausalLM

    with torch.device("meta"):
        model = NemotronHForCausalLM(config)

    non_expert_bytes = _estimate_non_expert_bytes(model)
    per_moe_bytes = _estimate_per_moe_layer_bytes(config, group_size=64)
    moe_layer_ids = [idx for idx, btype in enumerate(config.layers_block_type) if btype == "moe"]

    eff_headroom_gib = 0.0 if (non_expert_bytes < 100 * (1024**2) and effective_budget_gib < 1.0) else headroom_gib
    avail_for_moe_bytes = max(0.0, (effective_budget_gib - eff_headroom_gib) * (1024**3) - non_expert_bytes)
    num_gpu_moe = min(len(moe_layer_ids), int(avail_for_moe_bytes // max(1, per_moe_bytes)))
    gpu_moe_set = set(moe_layer_ids[:num_gpu_moe]) if is_gpu_device(target_dev) else set()

    experts_by_layer: dict[int, W4A8NemotronHExperts] = {}
    loaded_bufs: dict[int, set[str]] = {}
    for layer_idx in moe_layer_ids:
        on_gpu = (layer_idx in gpu_moe_set) and is_gpu_device(target_dev)
        mod = W4A8NemotronHExperts(
            config,
            group_size=64,
            storage_device=target_dev if on_gpu else torch.device("cpu"),
            pin_memory=(not on_gpu and target_dev.type == "cuda"),
            prefer_fp8_tc=prefer_fp8_tc,
        )
        model.model.layers[layer_idx].mixer.experts = mod
        experts_by_layer[layer_idx] = mod
        loaded_bufs[layer_idx] = set()

    shards = _list_checkpoint_shards(model_dir)
    for shard_idx, shard_path in enumerate(shards, start=1):
        for raw_key, raw_tensor in _iter_safetensors_sequential(shard_path):
            norm_key = "model." + raw_key[len("backbone.") :] if raw_key.startswith("backbone.") else raw_key
            m = W4A8_EXPERT_BUF_RE.match(norm_key)
            if m:
                l_idx = int(m.group("layer"))
                buf_name = m.group("buf")
                if l_idx in experts_by_layer:
                    getattr(experts_by_layer[l_idx], buf_name).copy_(raw_tensor)
                    loaded_bufs[l_idx].add(buf_name)
                del raw_tensor
                continue
            _set_nested_tensor(model, norm_key, raw_tensor, target_dev)
            del raw_tensor
        if is_gpu_device(target_dev):
            empty_accelerator_cache(target_dev)
        if len(shards) > 1:
            print(f"[w4a8-moe] streamed shard {shard_idx}/{len(shards)}: {shard_path.name}", flush=True)

    if config.tie_word_embeddings and model.lm_head.weight.is_meta:
        model.tie_weights()

    meta_left = [n for n, p in model.named_parameters() if p.is_meta] + [
        n for n, b in model.named_buffers() if b.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remain after W4A8 load: {meta_left[:10]}")

    expected_bufs = {"up_packed", "up_scales", "down_packed", "down_scales"}
    for l_idx, seen in loaded_bufs.items():
        if seen != expected_bufs:
            raise RuntimeError(f"W4A8 MoE layer {l_idx} missing buffers: {sorted(expected_bufs - seen)}")

    for p in model.parameters():
        p.requires_grad_(False)

    act_backend = (
        "fp8_e4m3fn_scaled_mm"
        if (prefer_fp8_tc and target_dev.type == "cuda" and torch.cuda.get_device_capability(target_dev) >= (8, 9))
        else "dynamic_int8_per_token"
    )
    info: dict[str, Any] = {
        "mode": "w4a8_g64_moe",
        "model_dir": str(model_dir),
        "format_version": quant_cfg.get("format_version"),
        "weight_bits": 4,
        "activation_bits": 8,
        "group_size": 64,
        "activation_backend": act_backend,
        "effective_budget_gib": effective_budget_gib,
        "headroom_gib": eff_headroom_gib,
        "non_expert_gib": non_expert_bytes / (1024**3),
        "per_moe_layer_gib": per_moe_bytes / (1024**3),
        "gpu_moe_layers": len(gpu_moe_set),
        "cpu_moe_layers": len(moe_layer_ids) - len(gpu_moe_set),
        "total_moe_layers": len(moe_layer_ids),
    }
    model._w4a8_moe_info = info
    if target_dev.type == "cuda":
        extra = (
            f" | alloc={torch.cuda.memory_allocated(device_index) / (1024**3):.2f}GiB"
            f" free={torch.cuda.mem_get_info(device_index)[0] / (1024**3):.2f}GiB"
        )
    elif target_dev.type == "mps":
        alloc_gib = (
            torch.mps.current_allocated_memory() / (1024**3)
            if hasattr(torch.mps, "current_allocated_memory")
            else 0.0
        )
        rec_gib = accelerator_budget_gib(target_dev, device_index)
        extra = f" | alloc={alloc_gib:.2f}GiB rec_max={rec_gib:.2f}GiB"
    else:
        extra = ""
    print(
        f"[w4a8-moe] ready: budget={effective_budget_gib:.2f}GiB act={act_backend} "
        f"non_expert={info['non_expert_gib']:.2f}GiB "
        f"moe_gpu={info['gpu_moe_layers']}/{info['total_moe_layers']} moe_cpu_pinned={info['cpu_moe_layers']} "
        f"({info['per_moe_layer_gib']:.3f}GiB/layer) kernels={active_kernels or 'reference'}{extra}",
        flush=True,
    )
    return model
