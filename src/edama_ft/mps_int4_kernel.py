from __future__ import annotations

import os
import threading
from typing import Any

import torch

from edama_ft.device_utils import is_mps_available

_COMPILE_LOCK = threading.Lock()
_COMPILED_LIB: Any = False

_METAL_INT4_SHADER_SRC = r"""
#include <metal_stdlib>
using namespace metal;

kernel void int4_moe_up_act_sg(
    device const bfloat* x [[buffer(0)]],
    device const uchar4* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const int* topk_idx [[buffer(3)]],
    device float* h_out [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& inter_dim [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    constant uint& num_experts [[buffer(8)]],
    constant uint& is_relu2 [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id.x * 4u + sg_id;
    uint tk = tg_id.y;
    if (row >= inter_dim) return;
    uint t = tk / top_k;
    int e_signed = topk_idx[tk];
    if (e_signed < 0 || uint(e_signed) >= num_experts) {
        if (lane == 0u) h_out[tk * inter_dim + row] = 0.0f;
        return;
    }
    uint e = uint(e_signed);
    uint n_groups = in_dim >> 6; // group_size = 64 -> 32 bytes = 8 uchar4 per group
    uint total_q4 = n_groups * 8u;
    uint q4_off = (e * inter_dim + row) * total_q4;
    uint s_off = (e * inter_dim + row) * n_groups;
    device const bfloat* xt = x + t * in_dim;

    float acc = 0.0f;
    for (uint idx = lane; idx < total_q4; idx += 32u) {
        uint g = idx >> 3;
        uint q = idx & 7u;
        uchar4 p4 = packed[q4_off + idx];
        uint xi = g * 64u + q * 8u;
        float partial = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uchar p = p4[j];
            uint xj = xi + j * 2u;
            partial += float(int(p & 0x0Fu) - 8) * float(xt[xj])
                     + float(int((p >> 4) & 0x0Fu) - 8) * float(xt[xj + 1u]);
        }
        acc += partial * float(scales[s_off + g]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (is_relu2 != 0u) {
            float r = max(acc, 0.0f);
            acc = r * r;
        }
        h_out[tk * inter_dim + row] = acc;
    }
}

kernel void int4_moe_down_reduce_sg(
    device const float* h_in [[buffer(0)]],
    device const uchar4* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const int* topk_idx [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant uint& in_dim [[buffer(6)]],
    constant uint& inter_dim [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    constant uint& num_experts [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id.x * 4u + sg_id;
    uint t = tg_id.y;
    if (row >= in_dim) return;
    uint n_groups = inter_dim >> 6;
    uint total_q4 = n_groups * 8u;
    float total = 0.0f;
    for (uint k = 0u; k < top_k; ++k) {
        uint tk = t * top_k + k;
        int e_signed = topk_idx[tk];
        if (e_signed < 0 || uint(e_signed) >= num_experts) continue;
        uint e = uint(e_signed);
        float w = topk_w[tk];
        uint q4_off = (e * in_dim + row) * total_q4;
        uint s_off = (e * in_dim + row) * n_groups;
        device const float* ht = h_in + tk * inter_dim;
        float acc = 0.0f;
        for (uint idx = lane; idx < total_q4; idx += 32u) {
            uint g = idx >> 3;
            uint q = idx & 7u;
            uchar4 p4 = packed[q4_off + idx];
            uint hi = g * 64u + q * 8u;
            float partial = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uchar p = p4[j];
                uint hj = hi + j * 2u;
                partial += float(int(p & 0x0Fu) - 8) * ht[hj]
                         + float(int((p >> 4) & 0x0Fu) - 8) * ht[hj + 1u];
            }
            acc += partial * float(scales[s_off + g]);
        }
        total += w * acc;
    }
    total = simd_sum(total);
    if (lane == 0u) {
        out[t * in_dim + row] = bfloat(total);
    }
}

kernel void int4_moe_up_act_1t(
    device const bfloat* x [[buffer(0)]],
    device const uchar4* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const int* topk_idx [[buffer(3)]],
    device float* h_out [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& inter_dim [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    constant uint& num_experts [[buffer(8)]],
    constant uint& is_relu2 [[buffer(9)]],
    uint3 tid [[thread_position_in_grid]]
) {
    uint row = tid.x;
    uint tk = tid.y;
    if (row >= inter_dim) return;
    uint t = tk / top_k;
    int e_signed = topk_idx[tk];
    if (e_signed < 0 || uint(e_signed) >= num_experts) {
        h_out[tk * inter_dim + row] = 0.0f;
        return;
    }
    uint e = uint(e_signed);
    uint n_groups = in_dim >> 6;
    uint q4_off = (e * inter_dim + row) * (n_groups * 8u);
    uint s_off = (e * inter_dim + row) * n_groups;
    device const bfloat* xt = x + t * in_dim;

    float acc = 0.0f;
    for (uint g = 0u; g < n_groups; ++g) {
        float gsum = 0.0f;
        uint qb = q4_off + g * 8u;
        uint xb = g * 64u;
        for (uint q = 0u; q < 8u; ++q) {
            uchar4 p4 = packed[qb + q];
            uint xi = xb + q * 8u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uchar p = p4[j];
                uint xj = xi + j * 2u;
                gsum += float(int(p & 0x0Fu) - 8) * float(xt[xj])
                      + float(int((p >> 4) & 0x0Fu) - 8) * float(xt[xj + 1u]);
            }
        }
        acc += gsum * float(scales[s_off + g]);
    }
    if (is_relu2 != 0u) {
        float r = max(acc, 0.0f);
        acc = r * r;
    }
    h_out[tk * inter_dim + row] = acc;
}

kernel void int4_moe_down_reduce_1t(
    device const float* h_in [[buffer(0)]],
    device const uchar4* packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const int* topk_idx [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant uint& in_dim [[buffer(6)]],
    constant uint& inter_dim [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    constant uint& num_experts [[buffer(9)]],
    uint2 tid [[thread_position_in_grid]]
) {
    uint row = tid.x;
    uint t = tid.y;
    if (row >= in_dim) return;
    uint n_groups = inter_dim >> 6;
    float total = 0.0f;
    for (uint k = 0u; k < top_k; ++k) {
        uint tk = t * top_k + k;
        int e_signed = topk_idx[tk];
        if (e_signed < 0 || uint(e_signed) >= num_experts) continue;
        uint e = uint(e_signed);
        float w = topk_w[tk];
        uint q4_off = (e * in_dim + row) * (n_groups * 8u);
        uint s_off = (e * in_dim + row) * n_groups;
        device const float* ht = h_in + tk * inter_dim;

        float acc = 0.0f;
        for (uint g = 0u; g < n_groups; ++g) {
            float gsum = 0.0f;
            uint qb = q4_off + g * 8u;
            uint hb = g * 64u;
            for (uint q = 0u; q < 8u; ++q) {
                uchar4 p4 = packed[qb + q];
                uint hi = hb + q * 8u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uchar p = p4[j];
                    uint hj = hi + j * 2u;
                    gsum += float(int(p & 0x0Fu) - 8) * ht[hj]
                          + float(int((p >> 4) & 0x0Fu) - 8) * ht[hj + 1u];
                }
            }
            acc += gsum * float(scales[s_off + g]);
        }
        total += w * acc;
    }
    out[t * in_dim + row] = bfloat(total);
}
"""


def _get_compiled_lib() -> Any | None:
    global _COMPILED_LIB
    if os.environ.get("EDAMA_DISABLE_MPS_METAL_KERNEL", "").strip() in ("1", "true", "yes"):
        return None
    if not is_mps_available() or not hasattr(torch.mps, "compile_shader"):
        return None
    if _COMPILED_LIB is not False:
        return _COMPILED_LIB
    with _COMPILE_LOCK:
        if _COMPILED_LIB is not False:
            return _COMPILED_LIB
        try:
            _COMPILED_LIB = torch.mps.compile_shader(_METAL_INT4_SHADER_SRC)
        except Exception:
            _COMPILED_LIB = None
        return _COMPILED_LIB


def is_mps_int4_kernel_available() -> bool:
    return _get_compiled_lib() is not None


def _quantize_a8_per_row(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    sx = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
    q = torch.round(xf / sx).clamp(-127.0, 127.0)
    return (q * sx).to(dtype=x.dtype).contiguous()


def mps_int4_moe_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    *,
    is_relu2: bool,
    is_w4a8: bool,
    act_fn: Any,
    num_experts: int,
    input_dim: int,
    intermediate_dim: int,
    group_size: int = 64,
) -> torch.Tensor | None:
    lib = _get_compiled_lib()
    if lib is None:
        return None
    if group_size != 64:
        return None
    if hidden_states.device.type != "mps" or up_packed.device.type != "mps":
        return None
    if (
        hidden_states.dtype != torch.bfloat16
        or up_scales.dtype != torch.bfloat16
        or down_scales.dtype != torch.bfloat16
    ):
        return None
    if input_dim % 64 != 0 or intermediate_dim % 64 != 0:
        return None
    t_dim = int(hidden_states.shape[0])
    top_k = int(top_k_index.shape[1])
    if t_dim <= 0 or top_k <= 0:
        return None

    x = _quantize_a8_per_row(hidden_states) if is_w4a8 else hidden_states.contiguous()
    idx = top_k_index.to(device=hidden_states.device, dtype=torch.int32).contiguous()
    w = top_k_weights.to(device=hidden_states.device, dtype=torch.float32).contiguous()
    u_p = up_packed if up_packed.is_contiguous() else up_packed.contiguous()
    u_s = up_scales if up_scales.is_contiguous() else up_scales.contiguous()
    d_p = down_packed if down_packed.is_contiguous() else down_packed.contiguous()
    d_s = down_scales if down_scales.is_contiguous() else down_scales.contiguous()

    h_buf = torch.empty((t_dim * top_k, intermediate_dim), device=hidden_states.device, dtype=torch.float32)
    out = torch.empty_like(x)
    relu2_flag = 1 if is_relu2 else 0

    if t_dim <= 8:
        tg_up = ((intermediate_dim + 3) // 4) * 128
        tg_dn = ((input_dim + 3) // 4) * 128
        lib.int4_moe_up_act_sg(
            x, u_p, u_s, idx, h_buf,
            input_dim, intermediate_dim, top_k, int(num_experts), relu2_flag,
            threads=(tg_up, t_dim * top_k, 1),
            group_size=(128, 1, 1),
        )
        if not is_relu2:
            h_buf = act_fn(h_buf).contiguous()
        if is_w4a8:
            h_buf = _quantize_a8_per_row(h_buf)
        lib.int4_moe_down_reduce_sg(
            h_buf, d_p, d_s, idx, w, out,
            input_dim, intermediate_dim, top_k, int(num_experts),
            threads=(tg_dn, t_dim),
            group_size=(128, 1),
        )
    else:
        lib.int4_moe_up_act_1t(
            x, u_p, u_s, idx, h_buf,
            input_dim, intermediate_dim, top_k, int(num_experts), relu2_flag,
            threads=(intermediate_dim, t_dim * top_k, 1),
        )
        if not is_relu2:
            h_buf = act_fn(h_buf).contiguous()
        if is_w4a8:
            h_buf = _quantize_a8_per_row(h_buf)
        lib.int4_moe_down_reduce_1t(
            h_buf, d_p, d_s, idx, w, out,
            input_dim, intermediate_dim, top_k, int(num_experts),
            threads=(input_dim, t_dim),
        )
    return out
