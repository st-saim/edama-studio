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
    _iter_safetensors_sequential,
    _list_checkpoint_shards,
    _set_nested_tensor,
)

TERNARY_EXPERT_BUF_RE = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mixer\.experts\.(?P<buf>up_q2|up_scales|down_q2|down_scales)$"
)


@dataclass(frozen=True)
class TernaryQuantSpec:
    format_version: str = "edama_ternary_q2_v1"
    group_size: int = 64
    values: tuple[int, int, int] = (-1, 0, 1)
    quantized_modules: str = "routed_moe_experts"
    non_expert_dtype: str = "bfloat16"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["values"] = list(self.values)
        return d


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
    elif imp.ndim == 3 and len(weight_shape) == 3 and imp.shape[0] == weight_shape[0] and imp.shape[1] == 1 and imp.shape[2] == in_dim:
        imp = imp.expand(weight_shape)
    elif imp.shape != weight_shape:
        raise ValueError(f"Incompatible importance shape {tuple(imp.shape)} for weight shape {weight_shape}")
    return imp.reshape(-1, n_groups, group_size)


def solve_optimal_ternary_group64(
    weight: torch.Tensor,
    importance: torch.Tensor | None = None,
    group_size: int = 64,
    chunk_experts: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    if group_size != 64:
        raise ValueError(f"Strict Q2_0 ternary layout requires group_size=64, got {group_size}")
    in_dim = int(weight.shape[-1])
    if in_dim % group_size != 0:
        raise ValueError(f"Last dimension {in_dim} is not divisible by group_size={group_size}")

    n_groups = in_dim // group_size
    leading = tuple(int(d) for d in weight.shape[:-1])
    out_qs = torch.empty((*leading, n_groups, group_size // 4), dtype=torch.uint8, device="cpu")
    out_scales = torch.empty((*leading, n_groups), dtype=torch.float16, device="cpu")

    # Chunk along the leading axis so 3D MoE expert tensors stay within ~2 GiB temporary VRAM.
    is_3d = weight.ndim == 3
    total_outer = int(weight.shape[0]) if is_3d else 1
    step = max(1, min(chunk_experts, total_outer)) if is_3d else 1

    neg_count = 0
    zero_count = 0
    pos_count = 0
    code3_count = 0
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

        qs_c, d_c, stats_c = _solve_ternary_chunk(w_slice, imp_slice, group_size)
        if is_3d:
            out_qs[start:end].copy_(qs_c.cpu())
            out_scales[start:end].copy_(d_c.cpu())
        else:
            out_qs.copy_(qs_c.cpu())
            out_scales.copy_(d_c.cpu())

        neg_count += int(stats_c["neg_count"])
        zero_count += int(stats_c["zero_count"])
        pos_count += int(stats_c["pos_count"])
        code3_count += int(stats_c["code3_count"])
        sum_w2 += stats_c["sum_w2"]
        sum_err2 += stats_c["sum_err2"]
        sum_aw2 += stats_c["sum_aw2"]
        sum_aerr2 += stats_c["sum_aerr2"]

    if code3_count != 0:
        raise RuntimeError(f"Illegal non-ternary code 3 emitted: {code3_count}")

    total_elems = max(1, neg_count + zero_count + pos_count)
    stats = {
        "total_elements": float(neg_count + zero_count + pos_count),
        "neg_fraction": neg_count / total_elems,
        "zero_fraction": zero_count / total_elems,
        "pos_fraction": pos_count / total_elems,
        "code_3_count": float(code3_count),
        "rel_l2_error": (sum_err2 ** 0.5) / max(sum_w2 ** 0.5, 1e-12),
        "rel_weighted_l2_error": (sum_aerr2 ** 0.5) / max(sum_aw2 ** 0.5, 1e-12),
    }
    return out_qs, out_scales, stats


@torch.no_grad()
def _solve_ternary_chunk(
    weight: torch.Tensor,
    importance: torch.Tensor | None,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    dev = weight.device
    leading = tuple(int(d) for d in weight.shape[:-1])
    in_dim = int(weight.shape[-1])
    n_groups = in_dim // group_size

    w = weight.float().reshape(-1, n_groups, group_size)
    # Outlier-aware weighting matches llama.cpp's imatrix heuristic without overflowing on zero groups.
    sigma2 = w.square().mean(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    imp = _normalize_importance(importance, tuple(weight.shape), n_groups, group_size, dev)
    if imp is None:
        a = torch.sqrt(sigma2 + w.square()).clamp(min=1e-12)
    else:
        a = (imp.clamp(min=0.0) * torch.sqrt(sigma2 + w.square())).clamp(min=1e-12)

    w_abs = w.abs()
    order = torch.argsort(w_abs, dim=-1, descending=True)
    w_sorted = w_abs.gather(-1, order)
    a_sorted = a.gather(-1, order)

    num = torch.cumsum(a_sorted * w_sorted, dim=-1)
    den = torch.cumsum(a_sorted, dim=-1).clamp(min=1e-12)
    score = num.square() / den
    k_best = torch.argmax(score, dim=-1, keepdim=True)
    d = (num.gather(-1, k_best) / den.gather(-1, k_best)).squeeze(-1).clamp(min=0.0, max=65504.0)

    del order, w_sorted, a_sorted, num, den, score, k_best, w_abs

    for _ in range(2):
        d_fp16 = d.clamp(min=0.0, max=65504.0).to(torch.float16)
        d_f = d_fp16.float()
        active = d_f > 0.0
        inv_d = torch.where(active, 1.0 / d_f.clamp(min=1e-8), torch.zeros_like(d_f))
        t = torch.round(w * inv_d.unsqueeze(-1)).clamp(-1.0, 1.0)
        denom = (a * t.square()).sum(dim=-1)
        d = torch.where(
            denom > 0.0,
            (a * w * t).sum(dim=-1) / denom.clamp(min=1e-12),
            torch.zeros_like(d),
        ).clamp(min=0.0, max=65504.0)

    d_fp16 = d.to(torch.float16)
    d_f = d_fp16.float()
    active = d_f > 0.0
    inv_d = torch.where(active, 1.0 / d_f.clamp(min=1e-8), torch.zeros_like(d_f))
    t_int = torch.where(
        active.unsqueeze(-1),
        torch.round(w * inv_d.unsqueeze(-1)).clamp(-1.0, 1.0).to(torch.int8),
        torch.zeros_like(w, dtype=torch.int8),
    )

    codes = (t_int + 1).to(torch.uint8)
    code3_count = int((codes > 2).sum().item())
    if code3_count != 0:
        raise RuntimeError(f"Illegal non-ternary code 3 emitted: {code3_count}")

    w_hat = t_int.float() * d_f.unsqueeze(-1)
    diff2 = (w - w_hat).square()
    sum_w2 = float(w.square().sum(dtype=torch.float64).item())
    sum_err2 = float(diff2.sum(dtype=torch.float64).item())
    sum_aw2 = float((a * w.square()).sum(dtype=torch.float64).item())
    sum_aerr2 = float((a * diff2).sum(dtype=torch.float64).item())

    neg_count = int((t_int == -1).sum().item())
    zero_count = int((t_int == 0).sum().item())
    pos_count = int((t_int == 1).sum().item())

    # Sequential 4-values-per-byte packing matches llama.cpp block_q2_0 (qs[b] holds c[4b..4b+3]).
    qs = (
        codes[..., 0::4]
        | (codes[..., 1::4] << 2)
        | (codes[..., 2::4] << 4)
        | (codes[..., 3::4] << 6)
    ).contiguous()

    return (
        qs.reshape(*leading, n_groups, group_size // 4),
        d_fp16.reshape(*leading, n_groups).contiguous(),
        {
            "neg_count": float(neg_count),
            "zero_count": float(zero_count),
            "pos_count": float(pos_count),
            "code3_count": float(code3_count),
            "sum_w2": sum_w2,
            "sum_err2": sum_err2,
            "sum_aw2": sum_aw2,
            "sum_aerr2": sum_aerr2,
        },
    )


def dequantize_ternary_q2(
    qs: torch.Tensor,
    scales: torch.Tensor,
    target_device: torch.device,
    target_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    q = qs.to(device=target_device, non_blocking=True)
    s = scales.to(device=target_device, dtype=target_dtype, non_blocking=True)
    c0 = (q & 0x03).to(target_dtype) - 1.0
    c1 = ((q >> 2) & 0x03).to(target_dtype) - 1.0
    c2 = ((q >> 4) & 0x03).to(target_dtype) - 1.0
    c3 = ((q >> 6) & 0x03).to(target_dtype) - 1.0
    unpacked = torch.stack((c0, c1, c2, c3), dim=-1).reshape(*s.shape, 64)
    unpacked.mul_(s.unsqueeze(-1))
    return unpacked.reshape(*s.shape[:-1], -1)


class _TernaryChunkedExpertMLPFn(torch.autograd.Function):
    # Re-dequantize per expert chunk during backward so autograd never holds all 23 BF16 expert layers in VRAM.
    @staticmethod
    def forward(
        ctx,
        x_chunk: torch.Tensor,
        up_q2_c: torch.Tensor,
        up_scales_c: torch.Tensor,
        down_q2_c: torch.Tensor,
        down_scales_c: torch.Tensor,
        act_fn,
        is_relu2: bool,
    ) -> torch.Tensor:
        dev = x_chunk.device
        dt = x_chunk.dtype
        w_up = dequantize_ternary_q2(up_q2_c, up_scales_c, dev, target_dtype=dt)
        u = torch.bmm(x_chunk, w_up.transpose(1, 2))
        del w_up
        h = act_fn(u)
        del u
        w_down = dequantize_ternary_q2(down_q2_c, down_scales_c, dev, target_dtype=dt)
        out = torch.bmm(h, w_down.transpose(1, 2))
        del w_down, h
        ctx.save_for_backward(x_chunk, up_q2_c, up_scales_c, down_q2_c, down_scales_c)
        ctx.act_fn = act_fn
        ctx.is_relu2 = is_relu2
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_chunk, up_q2_c, up_scales_c, down_q2_c, down_scales_c = ctx.saved_tensors
        dev = x_chunk.device
        dt = x_chunk.dtype
        gy = grad_out.to(dtype=dt)
        w_down = dequantize_ternary_q2(down_q2_c, down_scales_c, dev, target_dtype=dt)
        grad_h = torch.bmm(gy, w_down)
        del w_down, gy
        w_up = dequantize_ternary_q2(up_q2_c, up_scales_c, dev, target_dtype=dt)
        u = torch.bmm(x_chunk, w_up.transpose(1, 2))
        if ctx.is_relu2:
            grad_u = grad_h * (2.0 * F.relu(u))
        else:
            with torch.enable_grad():
                u_req = u.detach().requires_grad_(True)
                h_req = ctx.act_fn(u_req)
                (grad_u,) = torch.autograd.grad(h_req, u_req, grad_h)
        del u, grad_h
        grad_x = torch.bmm(grad_u.to(dtype=w_up.dtype), w_up)
        del w_up, grad_u
        return grad_x, None, None, None, None, None, None


class TernaryNemotronHExperts(nn.Module):
    # Buffer names intentionally omit 'up_proj'/'down_proj' so PEFT adapts shared_experts cleanly.
    def __init__(
        self,
        config,
        group_size: int = 64,
        storage_device: torch.device | str = "cpu",
        pin_memory: bool = False,
        expert_chunk_size: int = 8,
    ) -> None:
        super().__init__()
        if group_size != 64:
            raise ValueError(f"TernaryNemotronHExperts requires group_size=64, got {group_size}")
        self.num_experts = int(config.n_routed_experts)
        self.input_dim = int(config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        if self.input_dim % 64 != 0 or self.intermediate_dim % 64 != 0:
            raise ValueError(f"Expert dims ({self.input_dim}, {self.intermediate_dim}) must divide by 64")
        self._is_relu2 = config.mlp_hidden_act == "relu2"
        self.act_fn = ACT2FN[config.mlp_hidden_act]
        self.group_size = 64
        self.expert_chunk_size = max(1, int(expert_chunk_size))

        dev = torch.device(storage_device)
        use_pin = bool(pin_memory and dev.type == "cpu" and torch.cuda.is_available())

        def _alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            t = torch.empty(shape, dtype=dtype, device=dev)
            return t.pin_memory() if use_pin else t

        n_up_groups = self.input_dim // 64
        n_down_groups = self.intermediate_dim // 64
        self.register_buffer(
            "up_q2",
            _alloc((self.num_experts, self.intermediate_dim, n_up_groups, 16), torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "up_scales",
            _alloc((self.num_experts, self.intermediate_dim, n_up_groups), torch.float16),
            persistent=True,
        )
        self.register_buffer(
            "down_q2",
            _alloc((self.num_experts, self.input_dim, n_down_groups, 16), torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "down_scales",
            _alloc((self.num_experts, self.input_dim, n_down_groups), torch.float16),
            persistent=True,
        )
        self.storage_device_str = str(dev)
        self.is_pinned = use_pin

    def storage_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.up_q2, self.up_scales, self.down_q2, self.down_scales)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return torch.zeros_like(hidden_states)

        dev = hidden_states.device
        dt = hidden_states.dtype
        _, top_k = top_k_index.shape
        with torch.no_grad():
            flat_experts = top_k_index.reshape(-1)
            valid_mask = (flat_experts >= 0) & (flat_experts < self.num_experts)
            valid_e = flat_experts[valid_mask]
            if valid_e.numel() == 0:
                return hidden_states * 0.0
            valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            valid_tok = torch.div(valid_pos, top_k, rounding_mode="floor")
            valid_k = valid_pos % top_k
            valid_w = top_k_weights[valid_tok, valid_k]

            order = torch.argsort(valid_e)
            sorted_e = valid_e[order]
            sorted_tok = valid_tok[order]
            sorted_w = valid_w[order]
            counts_cpu = torch.bincount(sorted_e, minlength=self.num_experts).cpu().tolist()

            active: list[tuple[int, int, int]] = []
            offset = 0
            for e_idx, cnt in enumerate(counts_cpu):
                if cnt > 0:
                    active.append((e_idx, offset, cnt))
                    offset += cnt
            # Group experts with similar token counts to minimize bmm padding overhead.
            active.sort(key=lambda item: item[2])

        final_hidden_states = torch.zeros_like(hidden_states)
        buf_dev = self.up_q2.device
        use_autograd_fn = torch.is_grad_enabled() and hidden_states.requires_grad

        for start in range(0, len(active), self.expert_chunk_size):
            chunk = active[start : start + self.expert_chunk_size]
            b_c = len(chunk)
            max_c = max(cnt for _, _, cnt in chunk)
            with torch.no_grad():
                tok_grid = torch.zeros((b_c, max_c), dtype=torch.long, device=dev)
                w_grid = torch.zeros((b_c, max_c, 1), dtype=top_k_weights.dtype, device=dev)
                e_ids: list[int] = []
                for row_i, (e_idx, off, cnt) in enumerate(chunk):
                    e_ids.append(e_idx)
                    tok_grid[row_i, :cnt] = sorted_tok[off : off + cnt]
                    w_grid[row_i, :cnt, 0] = sorted_w[off : off + cnt]
                e_ids_buf = torch.tensor(e_ids, dtype=torch.long, device=buf_dev)
                up_q2_c = self.up_q2[e_ids_buf]
                up_sc_c = self.up_scales[e_ids_buf]
                down_q2_c = self.down_q2[e_ids_buf]
                down_sc_c = self.down_scales[e_ids_buf]

            x_chunk = hidden_states[tok_grid]
            if use_autograd_fn:
                y_chunk = _TernaryChunkedExpertMLPFn.apply(
                    x_chunk,
                    up_q2_c,
                    up_sc_c,
                    down_q2_c,
                    down_sc_c,
                    self.act_fn,
                    self._is_relu2,
                )
            else:
                w_up = dequantize_ternary_q2(up_q2_c, up_sc_c, dev, target_dtype=dt)
                u = torch.bmm(x_chunk, w_up.transpose(1, 2))
                del w_up
                h = self.act_fn(u)
                del u
                w_down = dequantize_ternary_q2(down_q2_c, down_sc_c, dev, target_dtype=dt)
                y_chunk = torch.bmm(h, w_down.transpose(1, 2))
                del w_down, h

            # Padded slots carry zero weight, so forward output and backward grad_y on padded rows are both zero.
            weighted = y_chunk * w_grid.to(dtype=y_chunk.dtype)
            final_hidden_states.index_add_(
                0,
                tok_grid.reshape(-1),
                weighted.reshape(-1, self.input_dim).to(dtype=final_hidden_states.dtype),
            )

        return final_hidden_states


def _resolve_ternary_model_dir(model_name_or_path: str) -> Path:
    path = Path(model_name_or_path)
    if path.is_dir():
        return path
    return Path(snapshot_download(repo_id=model_name_or_path, repo_type="model"))


def _estimate_per_ternary_moe_bytes(config) -> int:
    num_e = int(config.n_routed_experts)
    in_dim = int(config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size)
    inter_dim = int(config.moe_intermediate_size)
    up_bytes = num_e * inter_dim * (in_dim // 64) * (16 + 2)
    down_bytes = num_e * in_dim * (inter_dim // 64) * (16 + 2)
    return up_bytes + down_bytes


def _set_non_expert_tensor(
    root: nn.Module,
    key: str,
    tensor: torch.Tensor,
    target_device: torch.device,
    compute_dtype: torch.dtype,
) -> None:
    if compute_dtype == torch.bfloat16:
        _set_nested_tensor(root, key, tensor, target_device)
        return
    parts = key.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    attr = parts[-1]
    keep_fp32 = any(key.endswith(suffix) for suffix in FP32_STRICT_SUFFIXES)
    dst_dtype = torch.float32 if keep_fp32 else compute_dtype
    materialized = tensor.to(device=target_device, dtype=dst_dtype).contiguous()
    if attr in parent._parameters:
        existing = parent._parameters[attr]
        req_grad = False if existing is None else existing.requires_grad
        param = nn.Parameter(materialized, requires_grad=req_grad)
        param._is_hf_initialized = True
        parent._parameters[attr] = param
    elif attr in parent._buffers:
        parent._buffers[attr] = materialized
    else:
        raise KeyError(f"Unexpected non-expert key not present on meta model: {key}")


def load_ternary_edama_model(
    model_name_or_path: str,
    vram_budget_gib: float | None = None,
    headroom_gib: float = 2.6,
    device_index: int = 0,
    compute_device: str | torch.device | None = None,
    compute_dtype: torch.dtype | None = None,
):
    if compute_device is not None:
        target_dev = torch.device(compute_device)
    else:
        target_dev = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")

    eff_dtype = torch.bfloat16 if compute_dtype is None else compute_dtype
    if target_dev.type == "cuda":
        if device_index != 0:
            raise RuntimeError(f"Only device_index=0 is permitted, got {device_index}.")
        from edama_ft.train_lora import enforce_single_gpu0

        enforce_single_gpu0()
        free_gib = torch.cuda.mem_get_info(device_index)[0] / (1024**3)
        effective_budget_gib = free_gib if vram_budget_gib is None else float(vram_budget_gib)
    else:
        effective_budget_gib = 15.0 if vram_budget_gib is None else float(vram_budget_gib)

    model_dir = _resolve_ternary_model_dir(model_name_or_path)
    quant_cfg_path = model_dir / "ternary_quant_config.json"
    if not quant_cfg_path.is_file():
        raise FileNotFoundError(f"Missing ternary_quant_config.json in {model_dir}")
    quant_cfg = json.loads(quant_cfg_path.read_text(encoding="utf-8"))
    if int(quant_cfg.get("group_size", 0)) != 64 or quant_cfg.get("values") != [-1, 0, 1]:
        raise ValueError(f"Unsupported ternary_quant_config.json: {quant_cfg}")

    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    config._attn_implementation = "sdpa"
    config.use_cache = False

    use_hub_kernels = target_dev.type == "cuda" and (int(getattr(config, "mamba_num_heads", 0)) % 8 == 0)
    active_kernels = _apply_hub_kernels_if_cuda(target_dev) if use_hub_kernels else {}

    from transformers import NemotronHForCausalLM

    with torch.device("meta"):
        model = NemotronHForCausalLM(config)

    non_expert_bytes = _estimate_non_expert_bytes(model)
    per_moe_bytes = _estimate_per_ternary_moe_bytes(config)
    moe_layer_ids = [idx for idx, btype in enumerate(config.layers_block_type) if btype == "moe"]

    eff_headroom_gib = 0.0 if (non_expert_bytes < 100 * (1024**2) and effective_budget_gib < 1.0) else headroom_gib
    avail_for_moe_bytes = max(0.0, (effective_budget_gib - eff_headroom_gib) * (1024**3) - non_expert_bytes)
    num_gpu_moe = min(len(moe_layer_ids), int(avail_for_moe_bytes // max(1, per_moe_bytes)))
    gpu_moe_set = set(moe_layer_ids[:num_gpu_moe]) if target_dev.type == "cuda" else set()

    experts_by_layer: dict[int, TernaryNemotronHExperts] = {}
    loaded_bufs: dict[int, set[str]] = {}
    for layer_idx in moe_layer_ids:
        on_gpu = (layer_idx in gpu_moe_set) and (target_dev.type == "cuda")
        mod = TernaryNemotronHExperts(
            config,
            group_size=64,
            storage_device=target_dev if on_gpu else torch.device("cpu"),
            pin_memory=(not on_gpu and target_dev.type == "cuda"),
        )
        model.model.layers[layer_idx].mixer.experts = mod
        experts_by_layer[layer_idx] = mod
        loaded_bufs[layer_idx] = set()

    shards = _list_checkpoint_shards(model_dir)
    for shard_idx, shard_path in enumerate(shards, start=1):
        for raw_key, raw_tensor in _iter_safetensors_sequential(shard_path):
            norm_key = "model." + raw_key[len("backbone.") :] if raw_key.startswith("backbone.") else raw_key
            m = TERNARY_EXPERT_BUF_RE.match(norm_key)
            if m:
                l_idx = int(m.group("layer"))
                buf_name = m.group("buf")
                if l_idx in experts_by_layer:
                    getattr(experts_by_layer[l_idx], buf_name).copy_(raw_tensor)
                    loaded_bufs[l_idx].add(buf_name)
                del raw_tensor
                continue
            _set_non_expert_tensor(model, norm_key, raw_tensor, target_dev, eff_dtype)
            del raw_tensor
        if target_dev.type == "cuda":
            torch.cuda.empty_cache()
        if len(shards) > 1:
            print(f"[ternary-moe] streamed shard {shard_idx}/{len(shards)}: {shard_path.name}", flush=True)

    if config.tie_word_embeddings and model.lm_head.weight.is_meta:
        model.tie_weights()

    meta_left = [n for n, p in model.named_parameters() if p.is_meta] + [
        n for n, b in model.named_buffers() if b.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remain after ternary load: {meta_left[:10]}")

    expected_bufs = {"up_q2", "up_scales", "down_q2", "down_scales"}
    for l_idx, seen in loaded_bufs.items():
        if seen != expected_bufs:
            raise RuntimeError(f"Ternary MoE layer {l_idx} missing buffers: {sorted(expected_bufs - seen)}")

    for p in model.parameters():
        p.requires_grad_(False)

    info: dict[str, Any] = {
        "mode": "ternary_q2_moe",
        "format_version": quant_cfg.get("format_version"),
        "group_size": 64,
        "values": [-1, 0, 1],
        "compute_dtype": str(eff_dtype).replace("torch.", ""),
        "effective_budget_gib": effective_budget_gib,
        "headroom_gib": eff_headroom_gib,
        "non_expert_gib": non_expert_bytes / (1024**3),
        "per_moe_layer_gib": per_moe_bytes / (1024**3),
        "gpu_moe_layers": len(gpu_moe_set),
        "cpu_moe_layers": len(moe_layer_ids) - len(gpu_moe_set),
        "total_moe_layers": len(moe_layer_ids),
    }
    model._ternary_moe_info = info
    extra = (
        f" | alloc={torch.cuda.memory_allocated(device_index) / (1024**3):.2f}GiB"
        f" free={torch.cuda.mem_get_info(device_index)[0] / (1024**3):.2f}GiB"
        if target_dev.type == "cuda"
        else ""
    )
    print(
        f"[ternary-moe] ready: budget={effective_budget_gib:.2f}GiB non_expert={info['non_expert_gib']:.2f}GiB "
        f"moe_gpu={info['gpu_moe_layers']}/{info['total_moe_layers']} moe_cpu_pinned={info['cpu_moe_layers']} "
        f"({info['per_moe_layer_gib']:.3f}GiB/layer) kernels={active_kernels or 'reference'}{extra}",
        flush=True,
    )
    return model
