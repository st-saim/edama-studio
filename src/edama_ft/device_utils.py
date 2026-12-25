from __future__ import annotations

import contextlib
from typing import Any

import torch


def is_mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def default_accelerator_device(device_index: int = 0, cpu_only: bool = False) -> torch.device:
    if cpu_only:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device(f"cuda:{device_index}")
    if is_mps_available():
        # Use explicit :0 index so equality checks against tensor.device match on MPS.
        return torch.device("mps:0")
    return torch.device("cpu")


def is_gpu_device(dev: torch.device | str) -> bool:
    return torch.device(dev).type in ("cuda", "mps")


def empty_accelerator_cache(dev: torch.device | str | None = None) -> None:
    if dev is not None:
        dev_type = torch.device(dev).type
        if dev_type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif dev_type == "mps" and is_mps_available() and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif is_mps_available() and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def accelerator_memory_info(dev: torch.device | str | None = None) -> dict[str, Any]:
    target_type = torch.device(dev).type if dev is not None else None
    if target_type in (None, "cuda") and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        alloc_b = torch.cuda.memory_allocated(0)
        res_b = torch.cuda.memory_reserved(0)
        return {
            "available": True,
            "type": "cuda",
            "name": torch.cuda.get_device_name(0),
            "allocated_gib": round(alloc_b / (1024**3), 3),
            "reserved_gib": round(res_b / (1024**3), 3),
            "free_gib": round(free_b / (1024**3), 3),
            "total_gib": round(total_b / (1024**3), 3),
        }
    if target_type in (None, "mps") and is_mps_available():
        alloc_b = int(torch.mps.current_allocated_memory()) if hasattr(torch.mps, "current_allocated_memory") else 0
        res_b = int(torch.mps.driver_allocated_memory()) if hasattr(torch.mps, "driver_allocated_memory") else alloc_b
        total_b = int(torch.mps.recommended_max_memory()) if hasattr(torch.mps, "recommended_max_memory") else 0
        free_b = max(0, total_b - alloc_b) if total_b > 0 else 0
        return {
            "available": True,
            "type": "mps",
            "name": "Apple Silicon (MPS)",
            "allocated_gib": round(alloc_b / (1024**3), 3),
            "reserved_gib": round(res_b / (1024**3), 3),
            "free_gib": round(free_b / (1024**3), 3),
            "total_gib": round(total_b / (1024**3), 3),
        }
    return {"available": False}


def accelerator_budget_gib(dev: torch.device, device_index: int = 0) -> float:
    if dev.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.mem_get_info(device_index)[0] / (1024**3)
    if dev.type == "mps" and is_mps_available() and hasattr(torch.mps, "recommended_max_memory"):
        return float(torch.mps.recommended_max_memory()) / (1024**3)
    return 15.0


def accelerator_autocast(dev: torch.device | str, dtype: torch.dtype = torch.bfloat16):
    dev_type = torch.device(dev).type
    if dev_type == "cuda":
        return torch.amp.autocast("cuda", dtype=dtype)
    if dev_type == "mps":
        return torch.amp.autocast("mps", dtype=dtype)
    return contextlib.nullcontext()
