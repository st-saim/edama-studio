from __future__ import annotations

import inspect
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any

import torch
from transformers import DynamicCache

from edama_ft.engram import EdamaEngramSidecar, EngramSessionState, _unwrap_backbone

_ASSISTANT_TURN_MARKER = "<|im_start|>assistant\n"


@dataclass
class KVCacheConfig:
    enabled: bool = True
    max_slots: int = 4
    cpu_offload_snapshots: bool = True
    compress_kv_int8: bool = False
    prefill_chunk_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def resolve_chunk_tokens(self, cpu_moe_layers: int = 0) -> int:
        if int(self.prefill_chunk_tokens) > 0:
            return int(self.prefill_chunk_tokens)
        return 16 if int(cpu_moe_layers) > 0 else 512


@dataclass(frozen=True)
class QuantizedInt8Tensor:
    qdata: torch.Tensor
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_device: torch.device

    def nbytes(self) -> int:
        return self.qdata.numel() * self.qdata.element_size() + self.scale.numel() * self.scale.element_size()

    def dequantize(self, target_device: torch.device | None = None) -> torch.Tensor:
        dev = target_device if target_device is not None else self.orig_device
        q_f32 = self.qdata.to(device=dev, dtype=torch.float32)
        s_f32 = self.scale.to(device=dev, dtype=torch.float32)
        return (q_f32 * s_f32).to(dtype=self.orig_dtype).contiguous()


@dataclass(frozen=True)
class LayerSnapshot:
    layer_class_name: str
    attrs: dict[str, Any]


@dataclass(frozen=True)
class PrefixSlot:
    token_ids: tuple[int, ...]
    layers: tuple[LayerSnapshot, ...]
    engram_snapshot: EngramSessionState | None
    has_engram: bool
    cpu_bytes: int


def quantize_per_head_token_int8(tensor: torch.Tensor) -> QuantizedInt8Tensor:
    orig_dtype = tensor.dtype
    orig_device = tensor.device
    t_cpu = tensor.detach().to(device="cpu", dtype=torch.float32)
    max_abs = t_cpu.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    qdata = torch.clamp(torch.round(t_cpu / scale), -127, 127).to(dtype=torch.int8).contiguous()
    return QuantizedInt8Tensor(
        qdata=qdata,
        scale=scale.contiguous(),
        orig_dtype=orig_dtype,
        orig_device=orig_device,
    )


def cache_kwarg_name(model: torch.nn.Module) -> str:
    target = model
    if hasattr(target, "get_base_model") and callable(target.get_base_model):
        try:
            unwrapped = target.get_base_model()
            if unwrapped is not None:
                target = unwrapped
        except Exception:
            pass
    try:
        params = inspect.signature(target.forward).parameters
        if "cache" in params:
            return "cache"
    except (TypeError, ValueError):
        pass
    return "past_key_values"


def _resolve_text_config(model: torch.nn.Module) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is None:
        cfg = _unwrap_backbone(model).config
    if hasattr(cfg, "get_text_config"):
        return cfg.get_text_config(decoder=True)
    return cfg


def _resolve_model_device(model: torch.nn.Module) -> torch.device:
    dev = getattr(model, "device", None)
    if dev is not None:
        return torch.device(dev)
    first_p = next(model.parameters(), None)
    if first_p is not None:
        return first_p.device
    return torch.device("cpu")


def split_stable_prefix_ids(prompt_text: str, full_input_ids: list[int], tokenizer: Any) -> list[int]:
    if len(full_input_ids) <= 1:
        return []
    pos = prompt_text.rfind(_ASSISTANT_TURN_MARKER)
    if pos >= 0:
        prefix_text = prompt_text[: pos + len(_ASSISTANT_TURN_MARKER)]
        cand_ids = [int(x) for x in tokenizer.encode(prefix_text, add_special_tokens=False)]
    else:
        cand_ids = list(full_input_ids[:-1])

    # Keep at least 1 trailing token for GenerationMixin so next_sequence_length never becomes 0.
    max_allowed = len(full_input_ids) - 1
    limit = min(len(cand_ids), max_allowed)
    common = 0
    while common < limit and cand_ids[common] == full_input_ids[common]:
        common += 1
    return full_input_ids[:common]


def _clone_value_for_snapshot(
    val: Any,
    *,
    cpu_offload: bool,
    compress_int8: bool,
    is_kv_tensor: bool,
) -> Any:
    if isinstance(val, torch.Tensor):
        if compress_int8 and cpu_offload and is_kv_tensor and val.is_floating_point() and val.numel() > 0 and val.ndim >= 2:
            return quantize_per_head_token_int8(val)
        target_dev = torch.device("cpu") if cpu_offload else val.device
        return val.detach().to(device=target_dev).clone()
    if isinstance(val, QuantizedInt8Tensor):
        return QuantizedInt8Tensor(
            qdata=val.qdata.clone(),
            scale=val.scale.clone(),
            orig_dtype=val.orig_dtype,
            orig_device=val.orig_device,
        )
    if isinstance(val, dict):
        return {
            k: _clone_value_for_snapshot(
                v,
                cpu_offload=cpu_offload,
                compress_int8=compress_int8,
                is_kv_tensor=is_kv_tensor,
            )
            for k, v in val.items()
        }
    if isinstance(val, list):
        return [
            _clone_value_for_snapshot(
                v,
                cpu_offload=cpu_offload,
                compress_int8=compress_int8,
                is_kv_tensor=is_kv_tensor,
            )
            for v in val
        ]
    if isinstance(val, tuple):
        return tuple(
            _clone_value_for_snapshot(
                v,
                cpu_offload=cpu_offload,
                compress_int8=compress_int8,
                is_kv_tensor=is_kv_tensor,
            )
            for v in val
        )
    if isinstance(val, torch.device):
        return torch.device("cpu") if cpu_offload else val
    return val


def _restore_value_from_snapshot(val: Any, target_device: torch.device) -> Any:
    if isinstance(val, QuantizedInt8Tensor):
        return val.dequantize(target_device)
    if isinstance(val, torch.Tensor):
        return val.detach().to(device=target_device).clone()
    if isinstance(val, dict):
        return {k: _restore_value_from_snapshot(v, target_device) for k, v in val.items()}
    if isinstance(val, list):
        return [_restore_value_from_snapshot(v, target_device) for v in val]
    if isinstance(val, tuple):
        return tuple(_restore_value_from_snapshot(v, target_device) for v in val)
    if isinstance(val, torch.device):
        return target_device
    return val


def _count_cpu_bytes(val: Any) -> int:
    if isinstance(val, QuantizedInt8Tensor):
        return val.nbytes()
    if isinstance(val, torch.Tensor):
        if val.device.type == "cpu":
            return val.numel() * val.element_size()
        return 0
    if isinstance(val, dict):
        return sum(_count_cpu_bytes(v) for v in val.values())
    if isinstance(val, (list, tuple)):
        return sum(_count_cpu_bytes(v) for v in val)
    return 0


def _count_all_tensor_bytes(val: Any) -> int:
    if isinstance(val, QuantizedInt8Tensor):
        return val.nbytes()
    if isinstance(val, torch.Tensor):
        return val.numel() * val.element_size()
    if isinstance(val, dict):
        return sum(_count_all_tensor_bytes(v) for v in val.values())
    if isinstance(val, (list, tuple)):
        return sum(_count_all_tensor_bytes(v) for v in val)
    return 0


def measure_active_cache_mib(cache: DynamicCache | None) -> tuple[float, float]:
    if cache is None:
        return 0.0, 0.0
    kv_bytes = 0
    ssm_bytes = 0
    for layer in getattr(cache, "layers", ()):
        cls_name = type(layer).__name__
        if cls_name == "DynamicLayer":
            kv_bytes += _count_all_tensor_bytes(getattr(layer, "keys", None))
            kv_bytes += _count_all_tensor_bytes(getattr(layer, "values", None))
        elif "LinearAttention" in cls_name:
            ssm_bytes += _count_all_tensor_bytes(getattr(layer, "conv_states", None))
            ssm_bytes += _count_all_tensor_bytes(getattr(layer, "recurrent_states", None))
            ssm_bytes += _count_all_tensor_bytes(getattr(layer, "cumulative_length_linear", None))
    mib = float(1024 * 1024)
    return round(kv_bytes / mib, 4), round(ssm_bytes / mib, 4)


class HybridPrefixCache:
    """Multi-slot prefix cache for NemotronH DynamicCache (Attention KV + Mamba-2 SSM) and EdamaEngramSidecar."""

    def __init__(self, config: KVCacheConfig | None = None) -> None:
        self.config = config or KVCacheConfig()
        self._lock = threading.RLock()
        self._slots: OrderedDict[tuple[int, ...], PrefixSlot] = OrderedDict()
        self._epoch = 0
        self._total_hits = 0
        self._total_misses = 0
        self._last_hit_tokens = 0
        self._last_new_tokens = 0
        self._last_hit_rate = 0.0
        self._last_active_kv_mib = 0.0
        self._last_active_ssm_mib = 0.0

    def invalidate(self) -> None:
        with self._lock:
            self._slots.clear()
            self._epoch += 1
            self._total_hits = 0
            self._total_misses = 0
            self._last_hit_tokens = 0
            self._last_new_tokens = 0
            self._last_hit_rate = 0.0
            self._last_active_kv_mib = 0.0
            self._last_active_ssm_mib = 0.0

    def update_config(self, config: KVCacheConfig) -> dict[str, Any]:
        with self._lock:
            self.config = config
            self.invalidate()
            return self.get_stats()

    def _snapshot_cpu_mib_unlocked(self) -> float:
        total_bytes = sum(slot.cpu_bytes for slot in self._slots.values())
        return round(total_bytes / float(1024 * 1024), 4)

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": bool(self.config.enabled),
                "prefix_hit_tokens": int(self._last_hit_tokens),
                "prefill_new_tokens": int(self._last_new_tokens),
                "hit_rate": float(self._last_hit_rate),
                "slots_used": len(self._slots),
                "max_slots": int(self.config.max_slots),
                "snapshot_cpu_mib": self._snapshot_cpu_mib_unlocked(),
                "active_kv_mib": float(self._last_active_kv_mib),
                "active_ssm_mib": float(self._last_active_ssm_mib),
                "cpu_offload_snapshots": bool(self.config.cpu_offload_snapshots),
                "compress_kv_int8": bool(self.config.compress_kv_int8),
                "prefill_chunk_tokens": int(self.config.prefill_chunk_tokens),
                "total_hits": int(self._total_hits),
                "total_misses": int(self._total_misses),
            }

    def record_bypass(self, prompt_tokens: int) -> dict[str, Any]:
        with self._lock:
            self._last_hit_tokens = 0
            self._last_new_tokens = int(prompt_tokens)
            self._last_hit_rate = 0.0
            return self.get_stats()

    def snapshot_dynamic_cache(
        self,
        cache: DynamicCache,
        token_ids: tuple[int, ...],
        sidecar: EdamaEngramSidecar | None = None,
    ) -> PrefixSlot:
        cpu_offload = bool(self.config.cpu_offload_snapshots)
        compress_int8 = bool(self.config.compress_kv_int8) and cpu_offload
        layer_snaps: list[LayerSnapshot] = []
        cpu_bytes = 0
        for layer in cache.layers:
            cls_name = type(layer).__name__
            is_dyn_kv = cls_name == "DynamicLayer"
            snap_attrs: dict[str, Any] = {}
            for attr_k, attr_v in vars(layer).items():
                cloned = _clone_value_for_snapshot(
                    attr_v,
                    cpu_offload=cpu_offload,
                    compress_int8=compress_int8,
                    is_kv_tensor=is_dyn_kv and attr_k in ("keys", "values"),
                )
                snap_attrs[attr_k] = cloned
                cpu_bytes += _count_cpu_bytes(cloned)
            layer_snaps.append(LayerSnapshot(layer_class_name=cls_name, attrs=snap_attrs))

        engram_snap: EngramSessionState | None = None
        if sidecar is not None:
            engram_dev = "cpu" if cpu_offload else None
            engram_snap = sidecar.clone_session(device=engram_dev)
            cpu_bytes += _count_cpu_bytes(engram_snap.prev_compressed)
            cpu_bytes += _count_cpu_bytes(engram_snap.conv_states)
            cpu_bytes += _count_cpu_bytes(engram_snap.mem_keys)
            cpu_bytes += _count_cpu_bytes(engram_snap.mem_values)

        return PrefixSlot(
            token_ids=token_ids,
            layers=tuple(layer_snaps),
            engram_snapshot=engram_snap,
            has_engram=sidecar is not None,
            cpu_bytes=cpu_bytes,
        )

    def restore_dynamic_cache(
        self,
        slot: PrefixSlot,
        text_config: Any,
        target_device: torch.device,
    ) -> DynamicCache:
        fresh = DynamicCache(config=text_config)
        if len(fresh.layers) != len(slot.layers):
            raise ValueError(f"Cache layer count mismatch ({len(fresh.layers)} vs {len(slot.layers)})")
        for dst_layer, snap_layer in zip(fresh.layers, slot.layers):
            for attr_k, attr_v in snap_layer.attrs.items():
                setattr(dst_layer, attr_k, _restore_value_from_snapshot(attr_v, target_device))
        return fresh

    def _lookup_best_slot(
        self,
        stable_prefix_ids: list[int],
        has_engram: bool,
    ) -> tuple[PrefixSlot | None, int]:
        with self._lock:
            epoch_now = self._epoch
            best_key: tuple[int, ...] | None = None
            best_slot: PrefixSlot | None = None
            prefix_len = len(stable_prefix_ids)
            for key, slot in self._slots.items():
                if slot.has_engram != has_engram:
                    continue
                k_len = len(key)
                if k_len == 0 or k_len > prefix_len:
                    continue
                if best_key is not None and k_len <= len(best_key):
                    continue
                if tuple(stable_prefix_ids[:k_len]) == key:
                    best_key = key
                    best_slot = slot
            if best_key is not None:
                self._slots.move_to_end(best_key)
            return best_slot, epoch_now

    def _store_slot(self, slot: PrefixSlot, expected_epoch: int) -> None:
        max_slots = max(0, int(self.config.max_slots))
        if max_slots <= 0 or not slot.token_ids:
            return
        with self._lock:
            if self._epoch != expected_epoch or not self.config.enabled:
                return
            self._slots[slot.token_ids] = slot
            self._slots.move_to_end(slot.token_ids)
            while len(self._slots) > max_slots:
                self._slots.popitem(last=False)

    def prepare_cache(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        prompt_text: str,
        full_input_ids: torch.Tensor,
        *,
        sidecar: EdamaEngramSidecar | None = None,
        cpu_moe_layers: int = 0,
        abort_event: threading.Event | None = None,
    ) -> tuple[DynamicCache, int, int, dict[str, Any]]:
        text_config = _resolve_text_config(model)
        dev = full_input_ids.device if full_input_ids is not None else _resolve_model_device(model)
        if not self.config.enabled or int(self.config.max_slots) <= 0:
            if sidecar is not None:
                sidecar.reset_state()
            fresh = DynamicCache(config=text_config)
            st = self.record_bypass(int(full_input_ids.shape[1]))
            return fresh, 0, int(full_input_ids.shape[1]), st

        full_ids_list = [int(x) for x in full_input_ids[0].tolist()]
        stable_prefix_ids = split_stable_prefix_ids(prompt_text, full_ids_list, tokenizer)
        target_len = len(stable_prefix_ids)

        best_slot, epoch_at_start = self._lookup_best_slot(stable_prefix_ids, has_engram=sidecar is not None)
        if best_slot is not None:
            hit_tokens = len(best_slot.token_ids)
            live_cache = self.restore_dynamic_cache(best_slot, text_config, dev)
            if sidecar is not None:
                if best_slot.engram_snapshot is not None:
                    sidecar.restore_session(best_slot.engram_snapshot, device=dev)
                else:
                    sidecar.reset_state()
        else:
            hit_tokens = 0
            live_cache = DynamicCache(config=text_config)
            if sidecar is not None:
                sidecar.reset_state()

        chunk_tokens = self.config.resolve_chunk_tokens(cpu_moe_layers=cpu_moe_layers)
        kw_cache = cache_kwarg_name(model)
        pos = hit_tokens
        bsz = int(full_input_ids.shape[0])
        while pos < target_len:
            if abort_event is not None and abort_event.is_set():
                break
            end = min(target_len, pos + chunk_tokens)
            chunk_ids = full_input_ids[:, pos:end]
            chunk_mask = torch.ones((bsz, end), dtype=torch.long, device=dev)
            fwd_kwargs: dict[str, Any] = {
                "input_ids": chunk_ids,
                "attention_mask": chunk_mask,
                kw_cache: live_cache,
                "use_cache": True,
                "logits_to_keep": 1,
            }
            model(**fwd_kwargs)
            pos = end

        aborted = bool(abort_event is not None and abort_event.is_set())
        if pos > hit_tokens and pos > 0 and not aborted:
            new_slot = self.snapshot_dynamic_cache(
                live_cache,
                tuple(stable_prefix_ids[:pos]),
                sidecar=sidecar,
            )
            self._store_slot(new_slot, expected_epoch=epoch_at_start)

        new_prefill_tokens = max(0, pos - hit_tokens)
        denom = hit_tokens + new_prefill_tokens
        hit_rate = round(hit_tokens / float(denom), 4) if denom > 0 else 0.0
        active_kv_mib, active_ssm_mib = measure_active_cache_mib(live_cache)

        with self._lock:
            if self._epoch == epoch_at_start:
                if hit_tokens > 0:
                    self._total_hits += 1
                else:
                    self._total_misses += 1
                self._last_hit_tokens = hit_tokens
                self._last_new_tokens = new_prefill_tokens
                self._last_hit_rate = hit_rate
                self._last_active_kv_mib = active_kv_mib
                self._last_active_ssm_mib = active_ssm_mib
            stats = self.get_stats()

        return live_cache, hit_tokens, new_prefill_tokens, stats
