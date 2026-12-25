from __future__ import annotations

import pytest
import torch
from transformers import NemotronHConfig

from edama_ft.device_utils import (
    accelerator_autocast,
    accelerator_budget_gib,
    accelerator_memory_info,
    default_accelerator_device,
    empty_accelerator_cache,
    is_gpu_device,
    is_mps_available,
)
from edama_ft.engram import EdamaEngramSidecar, EngramHyperConfig
from edama_ft.mps_ternary_kernel import is_mps_ternary_kernel_available, mps_ternary_moe_forward
from edama_ft.ternary_moe import TernaryNemotronHExperts
from edama_studio.runtime import RuntimeManager


def test_device_utils_cpu_only():
    dev = default_accelerator_device(cpu_only=True)
    assert dev == torch.device("cpu")
    assert not is_gpu_device(dev)
    empty_accelerator_cache(dev)
    with accelerator_autocast(dev, dtype=torch.bfloat16):
        x = torch.ones(2, 2)
        assert (x + x).sum().item() == 8.0


def test_device_utils_default_and_memory_info():
    dev = default_accelerator_device(0)
    if torch.cuda.is_available():
        assert dev == torch.device("cuda:0")
        assert is_gpu_device(dev)
    elif is_mps_available():
        assert dev == torch.device("mps:0")
        assert is_gpu_device(dev)
        mem = accelerator_memory_info(dev)
        assert mem["available"] is True
        assert mem["type"] == "mps"
        assert mem["total_gib"] > 0.0
        assert accelerator_budget_gib(dev) > 0.0
    else:
        assert dev == torch.device("cpu")


@pytest.mark.skipif(not is_mps_available(), reason="MPS not available")
def test_mps_ternary_moe_engram_and_runtime_status(tmp_path):
    dev = torch.device("mps:0")
    cfg = NemotronHConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        num_hidden_layers=2,
        layers_block_type=["mamba", "moe"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        mamba_num_heads=4,
        mamba_head_dim=32,
        ssm_state_size=16,
        conv_kernel=4,
        n_groups=1,
        chunk_size=16,
    )
    exp = TernaryNemotronHExperts(cfg, group_size=64, storage_device=dev, pin_memory=False)
    exp.up_q2.fill_(0b10010010)
    exp.up_scales.fill_(0.05)
    exp.down_q2.fill_(0b10010010)
    exp.down_scales.fill_(0.05)

    h = torch.randn(3, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    topk_idx = torch.randint(0, 4, (3, 2), device=dev)
    topk_w = torch.softmax(torch.randn(3, 2, device=dev, dtype=torch.bfloat16), dim=-1)
    with accelerator_autocast(dev, dtype=torch.bfloat16):
        out = exp(h, topk_idx, topk_w)
    assert out.device == dev
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    ecfg = EngramHyperConfig(
        tokenizer_name_or_path="dummy",
        vocab_size=128,
        hidden_size=128,
        layer_ids=[0],
        max_ngram_size=3,
        n_embed_per_ngram=64,
        n_head_per_ngram=4,
        kernel_size=4,
    )
    sidecar = EdamaEngramSidecar(ecfg, lookup_table=torch.arange(128, dtype=torch.long), compressed_pad_id=1, cpu_offload=False)
    sidecar.move_to_device(dev, dtype=torch.bfloat16)
    x = torch.randn(1, 4, 128, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, 128, (1, 4), device=dev)
    y = sidecar.layers["0"](x, ids, session=sidecar._session, use_session=True)
    assert y.device == dev
    assert torch.isfinite(y).all()

    mgr = RuntimeManager(work_dir=tmp_path)
    status = mgr.get_status()
    assert status["gpu"]["available"] is True
    assert status["gpu"]["type"] == "mps"
    empty_accelerator_cache(dev)


@pytest.mark.skipif(not is_mps_available(), reason="MPS not available")
@pytest.mark.parametrize("t_dim", [1, 4, 16])
def test_metal_ternary_moe_matches_reference(monkeypatch, t_dim):
    assert is_mps_ternary_kernel_available()
    dev = torch.device("mps:0")
    cfg = NemotronHConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        num_hidden_layers=2,
        layers_block_type=["mamba", "moe"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        n_routed_experts=8,
        num_experts_per_tok=3,
        mamba_num_heads=4,
        mamba_head_dim=32,
        ssm_state_size=16,
        conv_kernel=4,
        n_groups=1,
        chunk_size=16,
    )
    torch.manual_seed(123 + t_dim)
    exp = TernaryNemotronHExperts(cfg, group_size=64, storage_device=dev, pin_memory=False)
    raw_u = torch.randint(0, 3, (8, 128, 2, 64), dtype=torch.uint8)
    exp.up_q2.copy_((raw_u[..., 0::4] | (raw_u[..., 1::4] << 2) | (raw_u[..., 2::4] << 4) | (raw_u[..., 3::4] << 6)).to(dev))
    exp.up_scales.copy_(torch.rand_like(exp.up_scales) * 0.05)
    raw_d = torch.randint(0, 3, (8, 128, 2, 64), dtype=torch.uint8)
    exp.down_q2.copy_((raw_d[..., 0::4] | (raw_d[..., 1::4] << 2) | (raw_d[..., 2::4] << 4) | (raw_d[..., 3::4] << 6)).to(dev))
    exp.down_scales.copy_(torch.rand_like(exp.down_scales) * 0.05)

    h = torch.randn(t_dim, 128, device=dev, dtype=torch.bfloat16)
    topk_idx = torch.randint(0, 8, (t_dim, 3), device=dev, dtype=torch.long)
    topk_w = torch.softmax(torch.randn(t_dim, 3, device=dev, dtype=torch.bfloat16), dim=-1)

    with torch.no_grad():
        out_metal = exp(h, topk_idx, topk_w)
        assert out_metal.device == dev and out_metal.dtype == torch.bfloat16
        assert torch.isfinite(out_metal).all()

        monkeypatch.setenv("EDAMA_DISABLE_MPS_METAL_KERNEL", "1")
        out_ref = exp(h, topk_idx, topk_w)
        max_err = (out_metal.float() - out_ref.float()).abs().max().item()
        assert max_err < 0.05, f"T={t_dim} max_err={max_err}"

    # Verify invalid expert indices (-1 and num_experts) are ignored cleanly.
    monkeypatch.delenv("EDAMA_DISABLE_MPS_METAL_KERNEL", raising=False)
    bad_idx = topk_idx.clone()
    bad_idx[0, 0] = -1
    bad_idx[0, 1] = cfg.n_routed_experts
    with torch.no_grad():
        out_bad_metal = exp(h, bad_idx, topk_w)
        monkeypatch.setenv("EDAMA_DISABLE_MPS_METAL_KERNEL", "1")
        out_bad_ref = exp(h, bad_idx, topk_w)
        assert torch.isfinite(out_bad_metal).all()
        assert (out_bad_metal.float() - out_bad_ref.float()).abs().max().item() < 0.05

    # Verify direct helper handles non-relu2 fallback and autograd still works on module.
    monkeypatch.delenv("EDAMA_DISABLE_MPS_METAL_KERNEL", raising=False)
    out_silu = mps_ternary_moe_forward(
        h, topk_idx, topk_w,
        exp.up_q2, exp.up_scales, exp.down_q2, exp.down_scales,
        is_relu2=False, act_fn=torch.nn.functional.silu,
        num_experts=8, input_dim=128, intermediate_dim=128,
    )
    assert out_silu is not None and torch.isfinite(out_silu).all()

    h_grad = h.detach().clone().requires_grad_(True)
    y = exp(h_grad, topk_idx, topk_w)
    y.sum().backward()
    assert h_grad.grad is not None and torch.isfinite(h_grad.grad).all()
