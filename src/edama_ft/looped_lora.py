from __future__ import annotations

import json
import weakref
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from safetensors.torch import load_file, save_file

from edama_ft.engram import _unwrap_backbone

LOOPED_CONFIG_NAME = "looped_lora_config.json"
LOOPED_WEIGHTS_NAME = "looped_lora.safetensors"


@dataclass(frozen=True)
class LoopedLoraConfig:
    format_version: str = "edama_looped_lora_v1"
    num_loops: int = 3
    assoc_rank: int = 32
    assoc_alpha: float = 64.0
    enable_moe_block_loops: bool = True
    enable_rank_loops: bool = True
    err_feedback_init: float = 0.5
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {self.num_loops}")
        if self.assoc_rank < 1:
            raise ValueError(f"assoc_rank must be >= 1, got {self.assoc_rank}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LoopedLoraConfig:
        return cls(
            format_version=str(raw.get("format_version", "edama_looped_lora_v1")),
            num_loops=int(raw.get("num_loops", 3)),
            assoc_rank=int(raw.get("assoc_rank", 32)),
            assoc_alpha=float(raw.get("assoc_alpha", 64.0)),
            enable_moe_block_loops=bool(raw.get("enable_moe_block_loops", True)),
            enable_rank_loops=bool(raw.get("enable_rank_loops", True)),
            err_feedback_init=float(raw.get("err_feedback_init", 0.5)),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
        )


class MoERecurrentStepCell(nn.Module):
    # Parameter names avoid the 'lora_' substring so PEFT excludes them from adapter_model.safetensors.
    def __init__(
        self,
        hidden_size: int,
        assoc_rank: int,
        assoc_alpha: float,
        err_feedback_init: float = 0.5,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.scaling = float(assoc_alpha) / float(assoc_rank)
        self.err_norm = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.err_scale = nn.Parameter(torch.tensor(float(err_feedback_init), dtype=torch.float32))
        self.shared_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.assoc_A = nn.Linear(hidden_size, assoc_rank, bias=False)
        self.assoc_B = nn.Linear(assoc_rank, hidden_size, bias=False)
        nn.init.kaiming_uniform_(self.assoc_A.weight, a=5.0**0.5)
        nn.init.zeros_(self.assoc_B.weight)

    def forward(
        self,
        h_cur: torch.Tensor,
        h_0: torch.Tensor,
        block_norm: nn.Module,
        shared_experts: nn.Module | None,
    ) -> torch.Tensor:
        u = block_norm(h_cur.to(dtype=block_norm.weight.dtype))
        err_in = (h_cur - h_0).to(dtype=self.err_norm.weight.dtype)
        err = self.err_norm(err_in)
        u_mod = (u + self.err_scale.to(dtype=u.dtype) * err.to(dtype=u.dtype)).to(dtype=h_cur.dtype)

        out = h_cur
        if shared_experts is not None:
            shared_delta = shared_experts(u_mod)
            out = out + torch.tanh(self.shared_gate).to(dtype=h_cur.dtype) * shared_delta.to(dtype=h_cur.dtype)
        assoc_in = u_mod.to(dtype=self.assoc_A.weight.dtype)
        assoc_delta = self.assoc_B(F.silu(self.assoc_A(assoc_in))) * self.scaling
        return out + assoc_delta.to(dtype=h_cur.dtype)


class RankRecurrentCell(nn.Module):
    def __init__(self, rank: int, num_extra_loops: int, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.steps = nn.ModuleList()
        for _ in range(num_extra_loops):
            proj_out = nn.Linear(rank, rank, bias=False)
            nn.init.zeros_(proj_out.weight)
            self.steps.append(
                nn.Sequential(
                    nn.RMSNorm(rank, eps=norm_eps),
                    nn.SiLU(),
                    proj_out,
                )
            )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if len(self.steps) == 0:
            return z
        target_dtype = self.steps[0][2].weight.dtype
        h = z.to(dtype=target_dtype)
        for step in self.steps:
            h = h + step(h)
        return h.to(dtype=z.dtype)


class LoopedLoraController(nn.Module):
    def __init__(self, cfg: LoopedLoraConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.moe_cells = nn.ModuleDict()
        self.rank_cells = nn.ModuleDict()
        self._orig_forwards: dict[int, Any] = {}
        self._hook_handles: list[Any] = []
        self._backbone_ref: Any = None

    def configure_for_model(
        self,
        model: nn.Module,
        is_trainable: bool = True,
    ) -> LoopedLoraController:
        backbone = _unwrap_backbone(model)
        # Weak reference avoids registering a submodule cycle with backbone._edama_loop_refiner.
        self._backbone_ref = weakref.ref(backbone)
        extra_loops = max(0, self.cfg.num_loops - 1)
        hidden_size = int(backbone.config.hidden_size)
        block_types = list(getattr(backbone.config, "layers_block_type", ()))

        first_param = next(backbone.parameters())
        base_dev = first_param.device
        base_dtype = first_param.dtype
        param_dtype = base_dtype
        for n, p in model.named_parameters():
            if "lora_A" in n:
                param_dtype = p.dtype
                base_dev = p.device
                break

        if self.cfg.enable_moe_block_loops and extra_loops > 0:
            for layer_idx, layer in enumerate(backbone.layers):
                btype = getattr(layer, "block_type", None)
                if btype is None and layer_idx < len(block_types):
                    btype = block_types[layer_idx]
                if btype != "moe":
                    continue
                cells = nn.ModuleList(
                    [
                        MoERecurrentStepCell(
                            hidden_size=hidden_size,
                            assoc_rank=self.cfg.assoc_rank,
                            assoc_alpha=self.cfg.assoc_alpha,
                            err_feedback_init=self.cfg.err_feedback_init,
                            norm_eps=self.cfg.norm_eps,
                        )
                        for _ in range(extra_loops)
                    ]
                )
                self.moe_cells[str(layer_idx)] = cells

        if self.cfg.enable_rank_loops and extra_loops > 0:
            for mod_name, mod in model.named_modules():
                if not mod_name.endswith(".lora_A.default"):
                    continue
                out_features = getattr(mod, "out_features", None)
                if out_features is None:
                    continue
                key = mod_name.replace(".", "__")
                self.rank_cells[key] = RankRecurrentCell(
                    rank=int(out_features),
                    num_extra_loops=extra_loops,
                    norm_eps=self.cfg.norm_eps,
                )

        target_dtype = param_dtype if is_trainable else base_dtype
        self.to(device=base_dev, dtype=target_dtype)
        for cell_list in self.moe_cells.values():
            for cell in cell_list:
                cell.err_scale.data = cell.err_scale.data.to(device=base_dev, dtype=torch.float32)
                cell.shared_gate.data = cell.shared_gate.data.to(device=base_dev, dtype=torch.float32)
        for p in self.parameters():
            p.requires_grad_(is_trainable)

        self._bind_hooks(model, backbone)
        return self

    def _bind_hooks(self, model: nn.Module, backbone: nn.Module) -> None:
        for key, cells in self.moe_cells.items():
            layer_idx = int(key)
            layer = backbone.layers[layer_idx]
            orig_fwd = layer.forward
            self._orig_forwards[layer_idx] = orig_fwd

            def make_wrapped_forward(layer_mod: nn.Module, base_fwd, step_cells: nn.ModuleList):
                def _apply_cells(cur_h: torch.Tensor, init_h: torch.Tensor) -> torch.Tensor:
                    shared = getattr(layer_mod.mixer, "shared_experts", None)
                    out_h = cur_h
                    for cell in step_cells:
                        out_h = cell(out_h, init_h, layer_mod.norm, shared)
                    return out_h

                def wrapped_forward(hidden_states, *args, **kwargs):
                    h_0 = hidden_states
                    h = base_fwd(hidden_states, *args, **kwargs)
                    if (
                        layer_mod.training
                        and torch.is_grad_enabled()
                        and getattr(layer_mod, "gradient_checkpointing", False)
                        and h.requires_grad
                    ):
                        return torch.utils.checkpoint.checkpoint(
                            _apply_cells,
                            h,
                            h_0,
                            use_reentrant=False,
                        )
                    return _apply_cells(h, h_0)

                return wrapped_forward

            layer.forward = make_wrapped_forward(layer, orig_fwd, cells)

        if self.rank_cells:
            for mod_name, mod in model.named_modules():
                if not mod_name.endswith(".lora_A.default"):
                    continue
                key = mod_name.replace(".", "__")
                if key not in self.rank_cells:
                    continue
                cell = self.rank_cells[key]

                def make_rank_hook(rank_cell: RankRecurrentCell):
                    def rank_hook(_mod, _inputs, output):
                        return rank_cell(output)

                    return rank_hook

                self._hook_handles.append(mod.register_forward_hook(make_rank_hook(cell)))

    def remove_hooks(self) -> None:
        backbone = self._backbone_ref() if self._backbone_ref is not None else None
        if backbone is not None:
            for layer_idx, orig_fwd in self._orig_forwards.items():
                backbone.layers[layer_idx].forward = orig_fwd
            if hasattr(backbone, "_edama_loop_refiner"):
                delattr(backbone, "_edama_loop_refiner")
        self._orig_forwards.clear()
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        self._backbone_ref = None

    def save_pretrained(self, output_dir: Path | str) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / LOOPED_CONFIG_NAME).write_text(
            json.dumps(self.cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(out / LOOPED_WEIGHTS_NAME))

    @classmethod
    def load_into_model(
        cls,
        model: nn.Module,
        checkpoint_dir: Path | str,
        is_trainable: bool = False,
    ) -> LoopedLoraController:
        ckpt = Path(checkpoint_dir)
        cfg = LoopedLoraConfig.from_dict(json.loads((ckpt / LOOPED_CONFIG_NAME).read_text(encoding="utf-8")))
        ctrl = attach_looped_lora(model, cfg, is_trainable=is_trainable)
        sd = load_file(str(ckpt / LOOPED_WEIGHTS_NAME))
        first_p = next(ctrl.parameters(), None)
        if first_p is not None:
            dev = first_p.device
            aligned = {}
            cur_sd = ctrl.state_dict()
            for k, v in sd.items():
                target_t = cur_sd[k]
                aligned[k] = v.to(device=dev, dtype=target_t.dtype)
            ctrl.load_state_dict(aligned, strict=True)
        else:
            ctrl.load_state_dict(sd, strict=True)
        for p in ctrl.parameters():
            p.requires_grad_(is_trainable)
        return ctrl


def get_looped_lora_controller(model: nn.Module) -> LoopedLoraController | None:
    try:
        backbone = _unwrap_backbone(model)
    except ValueError:
        return None
    ctrl = getattr(backbone, "_edama_loop_refiner", None)
    return ctrl if isinstance(ctrl, LoopedLoraController) else None


def attach_looped_lora(
    model: nn.Module,
    cfg: LoopedLoraConfig,
    is_trainable: bool = True,
) -> LoopedLoraController:
    if cfg.num_loops <= 1:
        raise ValueError("attach_looped_lora requires cfg.num_loops >= 2.")
    backbone = _unwrap_backbone(model)
    if getattr(backbone, "_edama_loop_refiner", None) is not None:
        raise RuntimeError("LoopedLoraController is already attached to this backbone.")
    ctrl = LoopedLoraController(cfg).configure_for_model(model, is_trainable=is_trainable)
    # Assign after configure_for_model so PEFT modules and device lookup resolve cleanly.
    backbone._edama_loop_refiner = ctrl
    return ctrl


def detach_looped_lora(model: nn.Module) -> None:
    ctrl = get_looped_lora_controller(model)
    if ctrl is not None:
        ctrl.remove_hooks()


def save_looped_lora(model: nn.Module, output_dir: Path | str) -> bool:
    ctrl = get_looped_lora_controller(model)
    if ctrl is None or ctrl.cfg.num_loops <= 1:
        return False
    ctrl.save_pretrained(output_dir)
    return True


def load_lora_adapter(
    base_model: nn.Module,
    lora_dir: Path | str,
    is_trainable: bool = False,
) -> PeftModel:
    path = Path(lora_dir)
    model = PeftModel.from_pretrained(base_model, str(path), is_trainable=is_trainable)
    if (path / LOOPED_CONFIG_NAME).is_file() and (path / LOOPED_WEIGHTS_NAME).is_file():
        LoopedLoraController.load_into_model(model, path, is_trainable=is_trainable)
    return model
