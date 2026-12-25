from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from edama_ft.compact_moe import Int4NemotronHExperts, dequantize_int4_per_group
from edama_ft.mps_int4_kernel import is_mps_int4_kernel_available
from edama_ft.mps_mamba2_kernel import install_mps_mamba2_patches, remove_mps_mamba2_patches
from edama_ft.mps_ternary_kernel import is_mps_ternary_kernel_available
from edama_ft.ternary_moe import TernaryNemotronHExperts, dequantize_ternary_q2
from edama_ft.w4a8_moe import W4A8NemotronHExperts

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
_PKG_CSRC_PATH = _PKG_DIR / "csrc" / "edama_cpu_moe.cpp"
_CSRC_PATH = _PKG_CSRC_PATH if _PKG_CSRC_PATH.is_file() else (_REPO_ROOT / "csrc" / "edama_cpu_moe.cpp")
_PREBUILT_DIR = _PKG_DIR / "prebuilt"
_RUST_DIR = _REPO_ROOT / "rust_cpu_moe"
_CACHE_DIR = Path.home() / ".cache" / "edama-studio"

_LOAD_LOCK = threading.Lock()
_CACHED_KERNEL: NativeCpuMoeKernel | None | bool = False
_AUTO_KERNEL = object()


@dataclass(frozen=True)
class NativeCpuMoeKernel:
    lib: ctypes.CDLL
    path: Path
    backend_name: str
    flags: int
    source_kind: str

    @property
    def has_openmp_or_pool(self) -> bool:
        return bool(self.flags & 1)

    @property
    def has_avx2_fma(self) -> bool:
        return bool(self.flags & 2)


def _bind_symbols(lib: ctypes.CDLL) -> tuple[str, int]:
    lib.edama_cpu_moe_backend_info.argtypes = []
    lib.edama_cpu_moe_backend_info.restype = ctypes.c_int32

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)

    lib.edama_cpu_moe_ternary_f32.argtypes = [
        c_f32_p, c_i32_p, c_f32_p,
        c_u8_p, c_u16_p, c_u8_p, c_u16_p,
        c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.edama_cpu_moe_ternary_f32.restype = None

    lib.edama_cpu_moe_int4_f32.argtypes = [
        c_f32_p, c_i32_p, c_f32_p,
        c_u8_p, c_u16_p, c_u8_p, c_u16_p,
        c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.edama_cpu_moe_int4_f32.restype = None

    flags = int(lib.edama_cpu_moe_backend_info())
    tags = []
    if flags & 4:
        tags.append("rust-cdylib")
    else:
        tags.append("cpp17")
    if flags & 2:
        tags.append("avx2+fma")
    if flags & 1:
        tags.append("multithread")
    return "+".join(tags), flags


def _lib_ext() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return ".dll"
    if sys_name == "darwin":
        return ".dylib"
    return ".so"


def _build_cpp_kernel() -> tuple[Path, str] | None:
    if not _CSRC_PATH.is_file():
        return None
    src_hash = hashlib.sha256(_CSRC_PATH.read_bytes()).hexdigest()[:12]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _CACHE_DIR / f"edama_cpu_moe_cpp_{src_hash}{_lib_ext()}"
    if out_path.is_file():
        return out_path, "cpp"

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is not None:
        cmd = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC"]
        machine = platform.machine().lower()
        if machine in ("x86_64", "amd64"):
            cmd.extend(["-march=native"])
        cmd.extend([str(_CSRC_PATH), "-o", str(out_path)])
        if platform.system().lower() != "windows":
            cmd.append("-pthread")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            fallback_cmd = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC", str(_CSRC_PATH), "-o", str(out_path)]
            if platform.system().lower() != "windows":
                fallback_cmd.append("-pthread")
            res2 = subprocess.run(fallback_cmd, capture_output=True, text=True)
            if res2.returncode != 0:
                return None
        return out_path, "cpp"

    if platform.system().lower() == "windows":
        cl = shutil.which("cl")
        if cl is not None:
            res = subprocess.run(
                [cl, "/nologo", "/O2", "/std:c++17", "/arch:AVX2", "/EHsc", "/LD", str(_CSRC_PATH), f"/Fe:{out_path}"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and out_path.is_file():
                return out_path, "cpp"
    return None


def _load_prebuilt_windows_kernel() -> tuple[Path, str] | None:
    if platform.system().lower() != "windows":
        return None
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    dll_path = _PREBUILT_DIR / "edama_cpu_moe_win_amd64.dll"
    if not dll_path.is_file():
        return None
    sha_path = _PREBUILT_DIR / "edama_cpu_moe_win_amd64.sha256"
    cargo_toml = _RUST_DIR / "Cargo.toml"
    lib_rs = _RUST_DIR / "src" / "lib.rs"
    if cargo_toml.is_file() and lib_rs.is_file() and shutil.which("cargo") is not None and sha_path.is_file():
        cur_hash = hashlib.sha256(cargo_toml.read_bytes() + lib_rs.read_bytes()).hexdigest()[:12]
        if sha_path.read_text(encoding="utf-8").strip() != cur_hash:
            return None
    return dll_path, "rust-prebuilt"


def _build_rust_kernel() -> tuple[Path, str] | None:
    cargo_toml = _RUST_DIR / "Cargo.toml"
    lib_rs = _RUST_DIR / "src" / "lib.rs"
    if not cargo_toml.is_file() or not lib_rs.is_file():
        return None
    cargo = shutil.which("cargo")
    if cargo is None:
        return None
    src_hash = hashlib.sha256(cargo_toml.read_bytes() + lib_rs.read_bytes()).hexdigest()[:12]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ext = _lib_ext()
    out_path = _CACHE_DIR / f"edama_cpu_moe_rs_{src_hash}{ext}"
    if out_path.is_file():
        return out_path, "rust"

    env = os.environ.copy()
    env.setdefault("RUSTFLAGS", "-C target-cpu=native")
    res = subprocess.run(
        [cargo, "build", "--release", "--offline"],
        cwd=str(_RUST_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        res = subprocess.run(
            [cargo, "build", "--release"],
            cwd=str(_RUST_DIR),
            env=env,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return None

    release_dir = _RUST_DIR / "target" / "release"
    candidates = [
        release_dir / f"edama_cpu_moe{ext}",
        release_dir / f"libedama_cpu_moe{ext}",
    ]
    for cand in candidates:
        if cand.is_file():
            shutil.copy2(cand, out_path)
            return out_path, "rust"
    return None


def load_native_cpu_moe(force_rebuild: bool = False) -> NativeCpuMoeKernel | None:
    global _CACHED_KERNEL
    with _LOAD_LOCK:
        if not force_rebuild and _CACHED_KERNEL is not False:
            return _CACHED_KERNEL if isinstance(_CACHED_KERNEL, NativeCpuMoeKernel) else None

        prefer = os.environ.get("EDAMA_CPU_MOE_BACKEND", "auto").strip().lower()
        if prefer == "pytorch":
            _CACHED_KERNEL = None
            return None

        if prefer == "rust":
            builders = [_load_prebuilt_windows_kernel, _build_rust_kernel, _build_cpp_kernel]
        elif prefer == "cpp":
            builders = [_build_cpp_kernel, _load_prebuilt_windows_kernel, _build_rust_kernel]
        else:
            builders = [_build_cpp_kernel, _load_prebuilt_windows_kernel, _build_rust_kernel]
        for builder in builders:
            try:
                built = builder()
            except Exception:
                built = None
            if built is None:
                continue
            lib_path, source_kind = built
            try:
                lib = ctypes.CDLL(str(lib_path))
                backend_name, flags = _bind_symbols(lib)
                kernel = NativeCpuMoeKernel(
                    lib=lib,
                    path=lib_path,
                    backend_name=backend_name,
                    flags=flags,
                    source_kind=source_kind,
                )
                _CACHED_KERNEL = kernel
                return kernel
            except OSError:
                continue

        print(
            "[cpu-moe] no native compiler found (g++/clang++/cargo); using PyTorch fallback. "
            "Install build-essential python3-dev on Ubuntu/WSL2 or Rust on Windows for native SIMD speed.",
            flush=True,
        )
        _CACHED_KERNEL = None
        return None


def _ptr_f32(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))


def _ptr_i32(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int32))


def _ptr_u8(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint8))


def _ptr_u16(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint16))


def _pytorch_ternary_cpu_fallback(
    x_cpu: torch.Tensor,
    top_k_idx_cpu: torch.Tensor,
    top_k_w_cpu: torch.Tensor,
    up_q2: torch.Tensor,
    up_scales: torch.Tensor,
    down_q2: torch.Tensor,
    down_scales: torch.Tensor,
    act_fn,
) -> torch.Tensor:
    out = torch.zeros_like(x_cpu, dtype=torch.float32)
    num_e = up_q2.shape[0]
    active_experts = [int(e) for e in torch.unique(top_k_idx_cpu).tolist() if 0 <= int(e) < num_e]
    for e_idx in active_experts:
        pos_tok, pos_k = torch.where(top_k_idx_cpu == e_idx)
        if pos_tok.numel() == 0:
            continue
        x_e = x_cpu[pos_tok].float()
        w_up = dequantize_ternary_q2(up_q2[e_idx], up_scales[e_idx], torch.device("cpu"), torch.float32)
        h = act_fn(F.linear(x_e, w_up))
        w_dn = dequantize_ternary_q2(down_q2[e_idx], down_scales[e_idx], torch.device("cpu"), torch.float32)
        y = F.linear(h, w_dn)
        out.index_add_(0, pos_tok, y * top_k_w_cpu[pos_tok, pos_k, None].float())
    return out


def _pytorch_int4_cpu_fallback(
    x_cpu: torch.Tensor,
    top_k_idx_cpu: torch.Tensor,
    top_k_w_cpu: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    act_fn,
    is_w4a8: bool,
) -> torch.Tensor:
    out = torch.zeros_like(x_cpu, dtype=torch.float32)
    num_e = up_packed.shape[0]
    active_experts = [int(e) for e in torch.unique(top_k_idx_cpu).tolist() if 0 <= int(e) < num_e]
    for e_idx in active_experts:
        pos_tok, pos_k = torch.where(top_k_idx_cpu == e_idx)
        if pos_tok.numel() == 0:
            continue
        x_e = x_cpu[pos_tok].float()
        if is_w4a8:
            sx = (x_e.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            x_e = torch.round(x_e / sx).clamp(-127.0, 127.0) * sx
        w_up = dequantize_int4_per_group(up_packed[e_idx], up_scales[e_idx], torch.device("cpu"), torch.float32)
        h = act_fn(F.linear(x_e, w_up))
        if is_w4a8:
            sh = (h.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            h = torch.round(h / sh).clamp(-127.0, 127.0) * sh
        w_dn = dequantize_int4_per_group(down_packed[e_idx], down_scales[e_idx], torch.device("cpu"), torch.float32)
        y = F.linear(h, w_dn)
        out.index_add_(0, pos_tok, y * top_k_w_cpu[pos_tok, pos_k, None].float())
    return out


def cpu_moe_ternary_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_q2: torch.Tensor,
    up_scales: torch.Tensor,
    down_q2: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    act_fn,
    num_threads: int | None = None,
    kernel: NativeCpuMoeKernel | None | object = _AUTO_KERNEL,
) -> torch.Tensor:
    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if t_dim == 0:
        return torch.zeros_like(hidden_states)
    e_dim, m_dim = int(up_q2.shape[0]), int(up_q2.shape[1])
    top_k = int(top_k_index.shape[1])

    x_cpu = hidden_states.detach().to(device="cpu", dtype=torch.float32).contiguous()
    idx_cpu = top_k_index.detach().to(device="cpu", dtype=torch.int32).contiguous()
    w_cpu = top_k_weights.detach().to(device="cpu", dtype=torch.float32).contiguous()

    kern = load_native_cpu_moe() if kernel is _AUTO_KERNEL else kernel
    if kern is not None and k_dim % 64 == 0 and m_dim % 64 == 0:
        out_cpu = torch.empty((t_dim, k_dim), dtype=torch.float32, device="cpu")
        kern.lib.edama_cpu_moe_ternary_f32(
            _ptr_f32(x_cpu),
            _ptr_i32(idx_cpu),
            _ptr_f32(w_cpu),
            _ptr_u8(up_q2),
            _ptr_u16(up_scales),
            _ptr_u8(down_q2),
            _ptr_u16(down_scales),
            _ptr_f32(out_cpu),
            t_dim,
            k_dim,
            m_dim,
            e_dim,
            top_k,
            1 if is_relu2 else 0,
            int(num_threads or 0),
        )
    else:
        out_cpu = _pytorch_ternary_cpu_fallback(
            x_cpu, idx_cpu.long(), w_cpu, up_q2, up_scales, down_q2, down_scales, act_fn
        )

    return out_cpu.to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=False)


def cpu_moe_int4_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    is_w4a8: bool,
    act_fn,
    num_threads: int | None = None,
    kernel: NativeCpuMoeKernel | None | object = _AUTO_KERNEL,
) -> torch.Tensor:
    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if t_dim == 0:
        return torch.zeros_like(hidden_states)
    e_dim, m_dim = int(up_packed.shape[0]), int(up_packed.shape[1])
    top_k = int(top_k_index.shape[1])

    x_cpu = hidden_states.detach().to(device="cpu", dtype=torch.float32).contiguous()
    idx_cpu = top_k_index.detach().to(device="cpu", dtype=torch.int32).contiguous()
    w_cpu = top_k_weights.detach().to(device="cpu", dtype=torch.float32).contiguous()

    kern = load_native_cpu_moe() if kernel is _AUTO_KERNEL else kernel
    if kern is not None and k_dim % 64 == 0 and m_dim % 64 == 0:
        out_cpu = torch.empty((t_dim, k_dim), dtype=torch.float32, device="cpu")
        kern.lib.edama_cpu_moe_int4_f32(
            _ptr_f32(x_cpu),
            _ptr_i32(idx_cpu),
            _ptr_f32(w_cpu),
            _ptr_u8(up_packed),
            _ptr_u16(up_scales),
            _ptr_u8(down_packed),
            _ptr_u16(down_scales),
            _ptr_f32(out_cpu),
            t_dim,
            k_dim,
            m_dim,
            e_dim,
            top_k,
            1 if is_relu2 else 0,
            1 if is_w4a8 else 0,
            int(num_threads or 0),
        )
    else:
        out_cpu = _pytorch_int4_cpu_fallback(
            x_cpu, idx_cpu.long(), w_cpu, up_packed, up_scales, down_packed, down_scales, act_fn, is_w4a8
        )

    return out_cpu.to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=False)


def install_hybrid_cpu_moe_patches(
    model: nn.Module,
    num_threads: int | None = None,
    max_cpu_batch_tokens: int = 16,
) -> dict[str, Any]:
    """Route CPU-offloaded MoE inference decode batches through native SIMD kernels."""
    kernel = load_native_cpu_moe()
    patched_layers = 0
    gpu_layers = 0
    cpu_layers = 0
    mps_ternary_layers = 0
    mps_w4a8_layers = 0
    mps_int4_layers = 0
    layer_residency: dict[str, str] = {}

    for name, mod in model.named_modules():
        if not isinstance(mod, (TernaryNemotronHExperts, W4A8NemotronHExperts, Int4NemotronHExperts)):
            continue
        is_cpu = False
        if isinstance(mod, TernaryNemotronHExperts):
            is_cpu = mod.up_q2.device.type == "cpu"
            if mod.up_q2.device.type == "mps":
                mps_ternary_layers += 1
        elif isinstance(mod, W4A8NemotronHExperts):
            is_cpu = mod.up_packed.device.type == "cpu"
            if mod.up_packed.device.type == "mps":
                mps_w4a8_layers += 1
        else:
            is_cpu = mod.up_packed.device.type == "cpu"
            if mod.up_packed.device.type == "mps":
                mps_int4_layers += 1
        if not is_cpu:
            gpu_layers += 1
            layer_residency[name] = "gpu"
            continue
        cpu_layers += 1
        if kernel is not None:
            layer_residency[name] = "cpu_simd"
        elif getattr(mod, "is_pinned", False) or torch.cuda.is_available():
            layer_residency[name] = "cpu_pinned_gpu_bmm"
        else:
            layer_residency[name] = "cpu_pytorch"
        if getattr(mod, "_edama_hybrid_patched", False):
            patched_layers += 1
            continue

        orig_forward = mod.forward
        mod._edama_orig_forward = orig_forward
        mod._edama_hybrid_patched = True

        if isinstance(mod, TernaryNemotronHExperts):
            def _make_ternary_fwd(experts: TernaryNemotronHExperts, orig_fn):
                def _hybrid_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                    t_dim = int(hidden_states.shape[0])
                    training_grad = torch.is_grad_enabled() and hidden_states.requires_grad
                    use_cpu_kernel = (
                        not training_grad
                        and experts.up_q2.device.type == "cpu"
                        and (
                            hidden_states.device.type == "cpu"
                            or (kernel is not None and t_dim <= max_cpu_batch_tokens)
                        )
                    )
                    if not use_cpu_kernel:
                        return orig_fn(hidden_states, top_k_index, top_k_weights)
                    return cpu_moe_ternary_forward(
                        hidden_states,
                        top_k_index,
                        top_k_weights,
                        experts.up_q2,
                        experts.up_scales,
                        experts.down_q2,
                        experts.down_scales,
                        is_relu2=experts._is_relu2,
                        act_fn=experts.act_fn,
                        num_threads=num_threads,
                        kernel=kernel,
                    )
                return _hybrid_fwd
            mod.forward = _make_ternary_fwd(mod, orig_forward)
        else:
            is_w4a8_mod = isinstance(mod, W4A8NemotronHExperts)
            def _make_int4_fwd(experts: Int4NemotronHExperts | W4A8NemotronHExperts, orig_fn, w4a8_flag: bool):
                def _hybrid_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                    t_dim = int(hidden_states.shape[0])
                    training_grad = torch.is_grad_enabled() and hidden_states.requires_grad
                    use_cpu_kernel = (
                        not training_grad
                        and experts.up_packed.device.type == "cpu"
                        and (
                            hidden_states.device.type == "cpu"
                            or (kernel is not None and t_dim <= max_cpu_batch_tokens)
                        )
                    )
                    if not use_cpu_kernel:
                        return orig_fn(hidden_states, top_k_index, top_k_weights)
                    act_name = (str(experts.act_fn) + " " + type(experts.act_fn).__name__).lower()
                    is_relu2 = ("relu" in act_name and ("2" in act_name or "squared" in act_name))
                    return cpu_moe_int4_forward(
                        hidden_states,
                        top_k_index,
                        top_k_weights,
                        experts.up_packed,
                        experts.up_scales,
                        experts.down_packed,
                        experts.down_scales,
                        is_relu2=is_relu2,
                        is_w4a8=w4a8_flag,
                        act_fn=experts.act_fn,
                        num_threads=num_threads,
                        kernel=kernel,
                    )
                return _hybrid_fwd
            mod.forward = _make_int4_fwd(mod, orig_forward, is_w4a8_mod)

        patched_layers += 1

    has_mps_moe = (mps_ternary_layers + mps_w4a8_layers + mps_int4_layers) > 0
    mps_mamba2_layers = install_mps_mamba2_patches(model) if gpu_layers > 0 or has_mps_moe else 0

    if kernel is not None:
        backend_name = kernel.backend_name
    elif torch.cuda.is_available():
        backend_name = "pytorch_gpu_bmm_fallback"
    else:
        backend_name = "pytorch_fallback"
    kernel_path = str(kernel.path) if kernel is not None else None
    if cpu_layers == 0 and gpu_layers > 0:
        if mps_ternary_layers > 0 and is_mps_ternary_kernel_available():
            backend_name = "metal_ternary+mamba2_fused" if mps_mamba2_layers > 0 else "metal_ternary_fused"
            kernel_path = "torch.mps.compile_shader"
        elif mps_w4a8_layers > 0 and is_mps_int4_kernel_available():
            backend_name = "metal_w4a8+mamba2_fused" if mps_mamba2_layers > 0 else "metal_w4a8_fused"
            kernel_path = "torch.mps.compile_shader"
        elif mps_int4_layers > 0 and is_mps_int4_kernel_available():
            backend_name = "metal_int4+mamba2_fused" if mps_mamba2_layers > 0 else "metal_int4_fused"
            kernel_path = "torch.mps.compile_shader"

    return {
        "backend": backend_name,
        "kernel_path": kernel_path,
        "has_avx2_fma": bool(kernel.has_avx2_fma) if kernel is not None else False,
        "has_multithread": bool(kernel.has_openmp_or_pool) if kernel is not None else False,
        "max_cpu_batch_tokens": max_cpu_batch_tokens,
        "gpu_moe_layers": gpu_layers,
        "cpu_moe_layers": cpu_layers,
        "patched_cpu_layers": patched_layers,
        "mps_mamba2_layers": mps_mamba2_layers,
        "layer_residency": layer_residency,
    }


def remove_hybrid_cpu_moe_patches(model: nn.Module) -> None:
    remove_mps_mamba2_patches(model)
    for mod in model.modules():
        if getattr(mod, "_edama_hybrid_patched", False) and hasattr(mod, "_edama_orig_forward"):
            mod.forward = mod._edama_orig_forward
            delattr(mod, "_edama_orig_forward")
            mod._edama_hybrid_patched = False
