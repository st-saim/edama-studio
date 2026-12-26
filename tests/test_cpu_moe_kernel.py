from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig

from edama_ft.compact_moe import Int4NemotronHExperts, dequantize_int4_per_group
from edama_ft.ternary_moe import (
    TernaryNemotronHExperts,
    dequantize_ternary_q2,
    solve_optimal_ternary_group64,
)
from edama_ft.w4a8_moe import W4A8NemotronHExperts, solve_optimal_int4_group64
from edama_studio.cpu_moe import (
    cpu_moe_int4_forward,
    cpu_moe_ternary_forward,
    install_hybrid_cpu_moe_patches,
    load_native_cpu_moe,
    remove_hybrid_cpu_moe_patches,
)


def _tiny_cfg() -> NemotronHConfig:
    return NemotronHConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        layers_block_type=["mamba", "moe", "attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        mamba_num_heads=4,
        mamba_head_dim=64,
        n_groups=2,
        ssm_state_size=16,
        expand=2,
        chunk_size=16,
        n_routed_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        n_shared_experts=1,
        mlp_hidden_act="relu2",
        experts_implementation="eager",
    )


def _ref_ternary(experts: TernaryNemotronHExperts, x, top_k_idx, top_k_w):
    out = torch.zeros_like(x, dtype=torch.float32)
    for e_idx in range(experts.num_experts):
        pos_tok, pos_k = torch.where(top_k_idx == e_idx)
        if pos_tok.numel() == 0:
            continue
        xe = x[pos_tok].float()
        w_up = dequantize_ternary_q2(experts.up_q2[e_idx], experts.up_scales[e_idx], torch.device("cpu"), torch.float32)
        w_dn = dequantize_ternary_q2(experts.down_q2[e_idx], experts.down_scales[e_idx], torch.device("cpu"), torch.float32)
        y = F.linear(experts.act_fn(F.linear(xe, w_up)), w_dn)
        out.index_add_(0, pos_tok, y * top_k_w[pos_tok, pos_k, None].float())
    return out


def _ref_int4(experts, x, top_k_idx, top_k_w, is_w4a8: bool):
    out = torch.zeros_like(x, dtype=torch.float32)
    for e_idx in range(experts.num_experts):
        pos_tok, pos_k = torch.where(top_k_idx == e_idx)
        if pos_tok.numel() == 0:
            continue
        xe = x[pos_tok].float()
        if is_w4a8:
            sx = (xe.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            xe = torch.round(xe / sx).clamp(-127.0, 127.0) * sx
        w_up = dequantize_int4_per_group(experts.up_packed[e_idx], experts.up_scales[e_idx], torch.device("cpu"), torch.float32)
        h = experts.act_fn(F.linear(xe, w_up))
        if is_w4a8:
            sh = (h.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            h = torch.round(h / sh).clamp(-127.0, 127.0) * sh
        w_dn = dequantize_int4_per_group(experts.down_packed[e_idx], experts.down_scales[e_idx], torch.device("cpu"), torch.float32)
        y = F.linear(h, w_dn)
        out.index_add_(0, pos_tok, y * top_k_w[pos_tok, pos_k, None].float())
    return out


def test_native_kernel_builds_and_matches_ternary_ref() -> None:
    os.environ.pop("EDAMA_CPU_MOE_BACKEND", None)
    kern = load_native_cpu_moe(force_rebuild=True)
    assert kern is not None, "Expected native C++ or Rust edama_cpu_moe library to build"

    cfg = _tiny_cfg()
    torch.manual_seed(13)
    up_w = torch.randn(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size, dtype=torch.bfloat16) * 0.1
    dn_w = torch.randn(cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size, dtype=torch.bfloat16) * 0.1
    up_q2, up_sc, _ = solve_optimal_ternary_group64(up_w, group_size=64)
    dn_q2, dn_sc, _ = solve_optimal_ternary_group64(dn_w, group_size=64)

    ex = TernaryNemotronHExperts(cfg, storage_device="cpu", pin_memory=False)
    ex.up_q2.copy_(up_q2)
    ex.up_scales.copy_(up_sc)
    ex.down_q2.copy_(dn_q2)
    ex.down_scales.copy_(dn_sc)

    for t_dim in (1, 5, 12):
        x = torch.randn(t_dim, cfg.hidden_size, dtype=torch.float32)
        idx = torch.randint(0, cfg.n_routed_experts, (t_dim, cfg.num_experts_per_tok), dtype=torch.long)
        if t_dim == 5:
            idx[2, 1] = -1
            idx[4, 2] = cfg.n_routed_experts
        w = torch.rand(t_dim, cfg.num_experts_per_tok, dtype=torch.float32)
        w = w / w.sum(dim=-1, keepdim=True)

        ref = _ref_ternary(ex, x, idx, w)
        got = cpu_moe_ternary_forward(
            x, idx, w, ex.up_q2, ex.up_scales, ex.down_q2, ex.down_scales,
            is_relu2=True, act_fn=ex.act_fn, num_threads=4, kernel=kern,
        )
        assert torch.allclose(got, ref, atol=2e-3, rtol=2e-3), (
            f"max_diff={(got - ref).abs().max().item()}"
        )

    x_empty = torch.zeros(0, cfg.hidden_size)
    y_empty = cpu_moe_ternary_forward(
        x_empty,
        torch.zeros(0, cfg.num_experts_per_tok, dtype=torch.long),
        torch.zeros(0, cfg.num_experts_per_tok),
        ex.up_q2, ex.up_scales, ex.down_q2, ex.down_scales,
        is_relu2=True, act_fn=ex.act_fn, num_threads=2, kernel=kern,
    )
    assert y_empty.shape == (0, cfg.hidden_size)


@pytest.mark.parametrize("is_w4a8", [False, True])
def test_native_kernel_matches_int4_and_w4a8_ref(is_w4a8: bool) -> None:
    kern = load_native_cpu_moe()
    assert kern is not None

    cfg = _tiny_cfg()
    torch.manual_seed(29 if is_w4a8 else 31)
    up_w = torch.randn(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size, dtype=torch.bfloat16) * 0.1
    dn_w = torch.randn(cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size, dtype=torch.bfloat16) * 0.1
    up_p, up_sc, _ = solve_optimal_int4_group64(up_w, group_size=64)
    dn_p, dn_sc, _ = solve_optimal_int4_group64(dn_w, group_size=64)

    cls = W4A8NemotronHExperts if is_w4a8 else Int4NemotronHExperts
    ex = cls(cfg, storage_device="cpu", pin_memory=False)
    ex.up_packed.copy_(up_p)
    ex.up_scales.copy_(up_sc)
    ex.down_packed.copy_(dn_p)
    ex.down_scales.copy_(dn_sc)

    x = torch.randn(4, cfg.hidden_size, dtype=torch.float32)
    idx = torch.randint(0, cfg.n_routed_experts, (4, cfg.num_experts_per_tok), dtype=torch.long)
    idx[1, 0] = -1
    w = torch.rand(4, cfg.num_experts_per_tok, dtype=torch.float32)
    w = w / w.sum(dim=-1, keepdim=True)

    ref = _ref_int4(ex, x, idx, w, is_w4a8=is_w4a8)
    got = cpu_moe_int4_forward(
        x, idx, w, ex.up_packed, ex.up_scales, ex.down_packed, ex.down_scales,
        is_relu2=True, is_w4a8=is_w4a8, act_fn=ex.act_fn, num_threads=4, kernel=kern,
    )
    assert torch.allclose(got, ref, atol=3e-3, rtol=3e-3), (
        f"is_w4a8={is_w4a8} max_diff={(got - ref).abs().max().item()}"
    )


def test_hybrid_patch_inference_and_autograd_preservation() -> None:
    cfg = _tiny_cfg()
    torch.manual_seed(41)
    ex = TernaryNemotronHExperts(cfg, storage_device="cpu", pin_memory=False)
    up_w = torch.randn(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size, dtype=torch.bfloat16) * 0.1
    dn_w = torch.randn(cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size, dtype=torch.bfloat16) * 0.1
    up_q2, up_sc, _ = solve_optimal_ternary_group64(up_w, group_size=64)
    dn_q2, dn_sc, _ = solve_optimal_ternary_group64(dn_w, group_size=64)
    ex.up_q2.copy_(up_q2)
    ex.up_scales.copy_(up_sc)
    ex.down_q2.copy_(dn_q2)
    ex.down_scales.copy_(dn_sc)

    x_eval = torch.randn(2, cfg.hidden_size, dtype=torch.float32)
    idx = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
    w = torch.full((2, 3), 1.0 / 3.0, dtype=torch.float32)
    ref = _ref_ternary(ex, x_eval, idx, w)

    info = install_hybrid_cpu_moe_patches(ex, num_threads=4)
    assert info["patched_cpu_layers"] == 1
    assert info["cpu_moe_layers"] == 1
    assert info["gpu_moe_layers"] == 0

    with torch.no_grad():
        got = ex(x_eval, idx, w)
    assert torch.allclose(got, ref, atol=2e-3, rtol=2e-3)

    x_tr = torch.randn(2, cfg.hidden_size, dtype=torch.float32, requires_grad=True)
    y_tr = ex(x_tr, idx, w)
    y_tr.sum().backward()
    assert x_tr.grad is not None and torch.isfinite(x_tr.grad).all()
    assert float(x_tr.grad.abs().sum().item()) > 0.0

    remove_hybrid_cpu_moe_patches(ex)
    assert not getattr(ex, "_edama_hybrid_patched", False)


def test_prebuilt_windows_dll_present_and_rust_avx2_parity(monkeypatch) -> None:
    from pathlib import Path
    from edama_studio import cpu_moe

    prebuilt = Path(cpu_moe.__file__).resolve().parent / "prebuilt" / "edama_cpu_moe_win_amd64.dll"
    sha_file = Path(cpu_moe.__file__).resolve().parent / "prebuilt" / "edama_cpu_moe_win_amd64.sha256"
    assert prebuilt.is_file() and prebuilt.stat().st_size > 10_000
    assert sha_file.is_file() and len(sha_file.read_text(encoding="utf-8").strip()) == 12

    # Explicitly passing kernel=None must stay on PyTorch fallback without re-loading a native library.
    monkeypatch.setattr(cpu_moe, "load_native_cpu_moe", lambda **_kw: (_ for _ in ()).throw(AssertionError("should not load")))
    cfg = _tiny_cfg()
    torch.manual_seed(53)
    ex = TernaryNemotronHExperts(cfg, storage_device="cpu", pin_memory=False)
    up_w = torch.randn(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size, dtype=torch.bfloat16) * 0.1
    dn_w = torch.randn(cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size, dtype=torch.bfloat16) * 0.1
    up_q2, up_sc, _ = solve_optimal_ternary_group64(up_w, group_size=64)
    dn_q2, dn_sc, _ = solve_optimal_ternary_group64(dn_w, group_size=64)
    ex.up_q2.copy_(up_q2)
    ex.up_scales.copy_(up_sc)
    ex.down_q2.copy_(dn_q2)
    ex.down_scales.copy_(dn_sc)
    x = torch.randn(2, cfg.hidden_size, dtype=torch.float32)
    idx = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
    w = torch.full((2, 3), 1.0 / 3.0, dtype=torch.float32)
    ref = _ref_ternary(ex, x, idx, w)
    got_fb = cpu_moe_ternary_forward(
        x, idx, w, ex.up_q2, ex.up_scales, ex.down_q2, ex.down_scales,
        is_relu2=True, act_fn=ex.act_fn, num_threads=2, kernel=None,
    )
    assert torch.allclose(got_fb, ref, atol=2e-3, rtol=2e-3)


def test_rust_avx2_kernel_matches_ternary_and_int4_refs(monkeypatch) -> None:
    import platform
    import shutil
    from edama_studio import cpu_moe

    if shutil.which("cargo") is None:
        pytest.skip("cargo not installed")
    monkeypatch.setenv("EDAMA_CPU_MOE_BACKEND", "rust")
    monkeypatch.setattr(cpu_moe, "_CACHED_KERNEL", False)
    try:
        kern = load_native_cpu_moe(force_rebuild=True)
        assert kern is not None and "rust" in kern.backend_name
        is_x86 = platform.machine().lower() in ("x86_64", "amd64", "x86")
        assert kern.has_avx2_fma is is_x86

        cfg = _tiny_cfg()
        torch.manual_seed(61)
        up_w = torch.randn(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size, dtype=torch.bfloat16) * 0.1
        dn_w = torch.randn(cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size, dtype=torch.bfloat16) * 0.1
        up_q2, up_sc, _ = solve_optimal_ternary_group64(up_w, group_size=64)
        dn_q2, dn_sc, _ = solve_optimal_ternary_group64(dn_w, group_size=64)
        ex_t = TernaryNemotronHExperts(cfg, storage_device="cpu", pin_memory=False)
        ex_t.up_q2.copy_(up_q2)
        ex_t.up_scales.copy_(up_sc)
        ex_t.down_q2.copy_(dn_q2)
        ex_t.down_scales.copy_(dn_sc)
        x = torch.randn(5, cfg.hidden_size, dtype=torch.float32)
        idx = torch.randint(0, cfg.n_routed_experts, (5, cfg.num_experts_per_tok), dtype=torch.long)
        w = torch.rand(5, cfg.num_experts_per_tok, dtype=torch.float32)
        w = w / w.sum(dim=-1, keepdim=True)
        got_t = cpu_moe_ternary_forward(
            x, idx, w, ex_t.up_q2, ex_t.up_scales, ex_t.down_q2, ex_t.down_scales,
            is_relu2=True, act_fn=ex_t.act_fn, num_threads=4, kernel=kern,
        )
        assert torch.allclose(got_t, _ref_ternary(ex_t, x, idx, w), atol=2e-3, rtol=2e-3)

        up_p, up_is, _ = solve_optimal_int4_group64(up_w, group_size=64)
        dn_p, dn_is, _ = solve_optimal_int4_group64(dn_w, group_size=64)
        for is_w4a8 in (False, True):
            cls = W4A8NemotronHExperts if is_w4a8 else Int4NemotronHExperts
            ex_i = cls(cfg, storage_device="cpu", pin_memory=False)
            ex_i.up_packed.copy_(up_p)
            ex_i.up_scales.copy_(up_is)
            ex_i.down_packed.copy_(dn_p)
            ex_i.down_scales.copy_(dn_is)
            got_i = cpu_moe_int4_forward(
                x, idx, w, ex_i.up_packed, ex_i.up_scales, ex_i.down_packed, ex_i.down_scales,
                is_relu2=True, is_w4a8=is_w4a8, act_fn=ex_i.act_fn, num_threads=4, kernel=kern,
            )
            assert torch.allclose(got_i, _ref_int4(ex_i, x, idx, w, is_w4a8=is_w4a8), atol=3e-3, rtol=3e-3)
    finally:
        monkeypatch.delenv("EDAMA_CPU_MOE_BACKEND", raising=False)
        monkeypatch.setattr(cpu_moe, "_CACHED_KERNEL", False)
