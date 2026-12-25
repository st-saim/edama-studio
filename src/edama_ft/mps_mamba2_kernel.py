from __future__ import annotations

import os
import threading
from typing import Any

import torch
import torch.nn as nn

from edama_ft.device_utils import is_mps_available

_COMPILE_LOCK = threading.Lock()
_COMPILED_LIB: Any = False

_METAL_MAMBA2_SRC = r"""
#include <metal_stdlib>
using namespace metal;

kernel void mps_causal_conv1d_update_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* conv_state [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& conv_dim [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    constant uint& use_silu [[buffer(8)]],
    uint2 tid [[thread_position_in_grid]]
) {
    uint c = tid.x;
    uint b = tid.y;
    if (c >= conv_dim) return;
    uint state_base = (b * conv_dim + c) * kernel_size;
    uint w_base = c * kernel_size;

    // Shift state left by 1 in-place and append new token x[b, c].
    // Matches DynamicCache: conv_state = [prev_{-(K-1)}, ..., prev_{-1}, new_x] -> conv over all K.
    float acc = (has_bias != 0u) ? float(bias[c]) : 0.0f;
    for (uint j = 0u; j + 1u < kernel_size; ++j) {
        bfloat shifted = conv_state[state_base + j + 1u];
        conv_state[state_base + j] = shifted;
        acc += float(shifted) * float(weight[w_base + j]);
    }
    bfloat x_new = x[b * conv_dim + c];
    conv_state[state_base + kernel_size - 1u] = x_new;
    acc += float(x_new) * float(weight[w_base + kernel_size - 1u]);

    if (use_silu != 0u) {
        acc = acc / (1.0f + exp(-acc));
    }
    out[b * conv_dim + c] = bfloat(acc);
}

static inline float softplus_f32(float v) {
    return (v > 20.0f) ? v : log(1.0f + exp(v));
}

kernel void mps_mamba2_ssm_step_f32state(
    device float* state [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device const bfloat* dt [[buffer(2)]],
    device const bfloat* A_log [[buffer(3)]],
    device const bfloat* B [[buffer(4)]],
    device const bfloat* C [[buffer(5)]],
    device const bfloat* D [[buffer(6)]],
    device const bfloat* dt_bias [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant uint& num_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant uint& n_groups [[buffer(11)]],
    constant uint& state_size [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id.x * 4u + sg_id;
    uint b = tg_id.y;
    uint total_rows = num_heads * head_dim;
    if (row >= total_rows) return;
    uint h = row / head_dim;
    uint d = row % head_dim;
    uint heads_per_group = num_heads / n_groups;
    uint g = h / heads_per_group;

    float x_val = float(x[b * total_rows + row]);
    float dt_val = softplus_f32(float(dt[b * num_heads + h]) + float(dt_bias[h]));
    float A_val = -exp(float(A_log[h]));
    float dA = exp(dt_val * A_val);
    float d_skip = float(D[h]);

    uint st_base = ((b * num_heads + h) * head_dim + d) * state_size;
    uint bc_base = (b * n_groups + g) * state_size;

    float partial = 0.0f;
    for (uint s = lane; s < state_size; s += 32u) {
        float st = state[st_base + s];
        float b_val = float(B[bc_base + s]);
        float c_val = float(C[bc_base + s]);
        st = st * dA + dt_val * b_val * x_val;
        state[st_base + s] = st;
        partial += st * c_val;
    }
    float y = simd_sum(partial);
    if (lane == 0u) {
        out[b * total_rows + row] = bfloat(y + d_skip * x_val);
    }
}

kernel void mps_mamba2_ssm_step_bf16state(
    device bfloat* state [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device const bfloat* dt [[buffer(2)]],
    device const bfloat* A_log [[buffer(3)]],
    device const bfloat* B [[buffer(4)]],
    device const bfloat* C [[buffer(5)]],
    device const bfloat* D [[buffer(6)]],
    device const bfloat* dt_bias [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant uint& num_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant uint& n_groups [[buffer(11)]],
    constant uint& state_size [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id.x * 4u + sg_id;
    uint b = tg_id.y;
    uint total_rows = num_heads * head_dim;
    if (row >= total_rows) return;
    uint h = row / head_dim;
    uint d = row % head_dim;
    uint heads_per_group = num_heads / n_groups;
    uint g = h / heads_per_group;

    float x_val = float(x[b * total_rows + row]);
    float dt_val = softplus_f32(float(dt[b * num_heads + h]) + float(dt_bias[h]));
    float A_val = -exp(float(A_log[h]));
    float dA = exp(dt_val * A_val);
    float d_skip = float(D[h]);

    uint st_base = ((b * num_heads + h) * head_dim + d) * state_size;
    uint bc_base = (b * n_groups + g) * state_size;

    float partial = 0.0f;
    for (uint s = lane; s < state_size; s += 32u) {
        float st = float(state[st_base + s]);
        float b_val = float(B[bc_base + s]);
        float c_val = float(C[bc_base + s]);
        st = st * dA + dt_val * b_val * x_val;
        state[st_base + s] = bfloat(st);
        partial += st * c_val;
    }
    float y = simd_sum(partial);
    if (lane == 0u) {
        out[b * total_rows + row] = bfloat(y + d_skip * x_val);
    }
}
"""


def _get_mamba2_lib() -> Any | None:
    global _COMPILED_LIB
    if os.environ.get("EDAMA_DISABLE_MPS_MAMBA2_KERNEL", "").strip() in ("1", "true", "yes"):
        return None
    if not is_mps_available() or not hasattr(torch.mps, "compile_shader"):
        return None
    if _COMPILED_LIB is not False:
        return _COMPILED_LIB
    with _COMPILE_LOCK:
        if _COMPILED_LIB is not False:
            return _COMPILED_LIB
        try:
            _COMPILED_LIB = torch.mps.compile_shader(_METAL_MAMBA2_SRC)
        except Exception:
            _COMPILED_LIB = None
        return _COMPILED_LIB


def is_mps_mamba2_kernel_available() -> bool:
    return _get_mamba2_lib() is not None


def _is_mamba2_mixer(mod: nn.Module) -> bool:
    return (
        type(mod).__name__ == "NemotronHMamba2Mixer"
        and hasattr(mod, "in_proj")
        and hasattr(mod, "conv1d")
        and hasattr(mod, "A_log")
        and hasattr(mod, "dt_bias")
        and hasattr(mod, "D")
        and hasattr(mod, "out_proj")
    )


def install_mps_mamba2_patches(model: nn.Module) -> int:
    """Install fused Metal T=1 decode patches on NemotronHMamba2Mixer modules residing on MPS."""
    lib = _get_mamba2_lib()
    if lib is None:
        return 0
    patched = 0
    dummy_bias_cache: dict[torch.device, torch.Tensor] = {}

    for mod in model.modules():
        if not _is_mamba2_mixer(mod):
            continue
        if mod.A_log.device.type != "mps":
            continue
        if getattr(mod, "_edama_mps_mamba2_patched", False):
            patched += 1
            continue

        orig_forward = mod.forward
        mod._edama_orig_mamba2_forward = orig_forward
        mod._edama_mps_mamba2_patched = True

        def _make_fwd(module: nn.Module, orig_fn):
            def _mps_mamba2_forward(
                hidden_states: torch.Tensor,
                cache: Any = None,
                attention_mask: torch.Tensor | None = None,
                **kwargs,
            ):
                active_lib = _get_mamba2_lib()
                if (
                    active_lib is None
                    or module.training
                    or torch.is_grad_enabled()
                    or hidden_states.device.type != "mps"
                    or hidden_states.dtype != torch.bfloat16
                    or hidden_states.shape[1] != 1
                    or cache is None
                ):
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                batch_size = int(hidden_states.shape[0])
                if attention_mask is not None and (batch_size > 1 or attention_mask.ndim != 2 or int(attention_mask.shape[1]) != 1):
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                layer_idx = module.layer_idx
                if not hasattr(cache, "get_conv_state") or not hasattr(cache, "get_recurrent_state"):
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                if hasattr(cache, "get_recurrent_states_to_keep") and cache.get_recurrent_states_to_keep(layer_idx) != 0:
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                cache_layers = getattr(cache, "layers", None)
                cache_layer = cache_layers[layer_idx] if (cache_layers is not None and layer_idx < len(cache_layers)) else None
                if cache_layer is None or getattr(cache_layer, "record_past", False):
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                if not getattr(cache_layer, "has_previous_state", [False])[0]:
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                conv_state = cache.get_conv_state(layer_idx, state_idx=0)
                rec_state = cache.get_recurrent_state(layer_idx, state_idx=0)
                if (
                    conv_state is None
                    or rec_state is None
                    or conv_state.device.type != "mps"
                    or rec_state.device.type != "mps"
                    or conv_state.dtype != torch.bfloat16
                    or rec_state.dtype not in (torch.bfloat16, torch.float32)
                    or not conv_state.is_contiguous()
                    or not rec_state.is_contiguous()
                ):
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                act_name = str(getattr(module, "activation", "silu") or "").lower()
                if act_name in ("silu", "swish"):
                    use_silu = 1
                elif act_name in ("", "none", "identity"):
                    use_silu = 0
                else:
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                w_conv = module.conv1d.weight
                if w_conv.dtype != torch.bfloat16:
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                b_conv = module.conv1d.bias
                if b_conv is not None and b_conv.dtype != torch.bfloat16:
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                dev = hidden_states.device
                conv_dim = int(module.conv_dim)
                inter_dim = int(module.intermediate_size)
                num_heads = int(module.num_heads)
                head_dim = int(module.head_dim)
                n_groups = int(module.n_groups)
                state_size = int(module.ssm_state_size)
                kernel_size = int(conv_state.shape[-1])
                if (
                    kernel_size < 1
                    or num_heads % n_groups != 0
                    or inter_dim != num_heads * head_dim
                    or int(w_conv.shape[-1]) != kernel_size
                ):
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                # 1. Input projection
                projected_states = module.in_proj(hidden_states)
                gate, h_bc, dt = projected_states.split([inter_dim, conv_dim, num_heads], dim=-1)
                x_conv = h_bc.contiguous().view(batch_size, conv_dim)
                w_2d = w_conv.squeeze(1).contiguous()
                if b_conv is not None:
                    bias_arg = b_conv.contiguous()
                    has_bias = 1
                else:
                    bias_arg = dummy_bias_cache.get(dev)
                    if bias_arg is None:
                        bias_arg = torch.zeros(1, device=dev, dtype=torch.bfloat16)
                        dummy_bias_cache[dev] = bias_arg
                    has_bias = 0

                # 2. Fused Metal causal_conv1d_update (updates conv_state in-place)
                conv_out = torch.empty((batch_size, conv_dim), device=dev, dtype=torch.bfloat16)
                active_lib.mps_causal_conv1d_update_bf16(
                    x_conv,
                    conv_state,
                    w_2d,
                    bias_arg,
                    conv_out,
                    conv_dim,
                    kernel_size,
                    has_bias,
                    use_silu,
                    threads=(conv_dim, batch_size),
                )
                cum_len = getattr(cache_layer, "cumulative_length_linear", None)
                if cum_len is not None:
                    cum_len.add_(1)

                # 3. Fused Metal Mamba-2 selective state update (updates rec_state in-place)
                ssm_x, B_t, C_t = torch.split(
                    conv_out,
                    [inter_dim, n_groups * state_size, n_groups * state_size],
                    dim=-1,
                )
                scan_out = torch.empty((batch_size, inter_dim), device=dev, dtype=torch.bfloat16)
                ssm_kernel = (
                    active_lib.mps_mamba2_ssm_step_f32state
                    if rec_state.dtype == torch.float32
                    else active_lib.mps_mamba2_ssm_step_bf16state
                )
                tg_rows = ((inter_dim + 3) // 4) * 128
                ssm_kernel(
                    rec_state,
                    ssm_x.contiguous(),
                    dt.contiguous().view(batch_size, num_heads),
                    module.A_log.contiguous(),
                    B_t.contiguous(),
                    C_t.contiguous(),
                    module.D.contiguous(),
                    module.dt_bias.contiguous(),
                    scan_out,
                    num_heads,
                    head_dim,
                    n_groups,
                    state_size,
                    threads=(tg_rows, batch_size),
                    group_size=(128, 1),
                )

                # 4. Gated norm and final linear projection
                normed = module.norm(scan_out.view(batch_size, 1, inter_dim), gate)
                return module.out_proj(normed.to(hidden_states.dtype))

            return _mps_mamba2_forward

        mod.forward = _make_fwd(mod, orig_forward)
        patched += 1
    return patched


def remove_mps_mamba2_patches(model: nn.Module) -> None:
    for mod in model.modules():
        if getattr(mod, "_edama_mps_mamba2_patched", False) and hasattr(mod, "_edama_orig_mamba2_forward"):
            mod.forward = mod._edama_orig_mamba2_forward
            delattr(mod, "_edama_orig_mamba2_forward")
            mod._edama_mps_mamba2_patched = False
