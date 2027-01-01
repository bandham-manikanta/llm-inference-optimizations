import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

torch.manual_seed(0)
device = "cuda"

B, T = 10, 7
HK, HV = 16, 32
K, V = 128, 128
scale = K ** -0.5

q = torch.nn.functional.normalize(torch.randn(1, B * T, HK, K, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
k = torch.nn.functional.normalize(torch.randn(1, B * T, HK, K, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
v = torch.randn(1, B * T, HV, V, device=device, dtype=torch.bfloat16) * 0.2
g = -torch.rand(1, B * T, HV, device=device, dtype=torch.float32) * 0.5
beta = torch.sigmoid(torch.randn(1, B * T, HV, device=device, dtype=torch.bfloat16))

num_slots = 32
# SGLang / FLA layout: [num_slots, HV, V, K]
state_init = torch.randn(num_slots, HV, V, K, device=device, dtype=torch.float32) * 0.1
indices = torch.arange(B, device=device, dtype=torch.int64)
cu_seqlens = torch.arange(0, (B + 1) * T, T, device=device, dtype=torch.int64)

s_ref = state_init.clone()
res = chunk_gated_delta_rule(
    q=q, k=k, v=v, g=g, beta=beta,
    scale=scale,
    initial_state=s_ref,
    initial_state_indices=indices,
    cu_seqlens=cu_seqlens,
    head_first=False,
    use_qk_l2norm_in_kernel=False,
    inplace_update=True,
)
o_ref = res[0] if isinstance(res, tuple) else res

@triton.jit
def _fused_recurrent_gdn_verify_kernel(
    Q, K_ptr, V_ptr, G, Beta, O,
    H_state, Indices, CuSeqlens,
    scale,
    stride_q_t, stride_q_h,
    stride_v_t, stride_v_h,
    stride_g_t, stride_g_h,
    stride_h_s, stride_h_h, stride_h_v, stride_h_k,
    HK: tl.constexpr, HV: tl.constexpr,
    KDIM: tl.constexpr, VDIM: tl.constexpr,
    BV: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)

    b = pid_bh // HV
    hv = pid_bh % HV
    hk = hv // (HV // HK)

    bos = tl.load(CuSeqlens + b)
    eos = tl.load(CuSeqlens + b + 1)
    T_len = eos - bos

    slot = tl.load(Indices + b)
    offs_v = pid_v * BV + tl.arange(0, BV)
    offs_k = tl.arange(0, KDIM)

    # Load state tile [BV, KDIM] (K is contiguous)
    h_ptr = H_state + slot * stride_h_s + hv * stride_h_h
    h = tl.load(h_ptr + offs_v[:, None] * stride_h_v + offs_k[None, :] * stride_h_k).to(tl.float32)

    for t in range(T_len):
        tok = bos + t
        b_q = tl.load(Q + tok * stride_q_t + hk * stride_q_h + offs_k).to(tl.float32) * scale
        b_k = tl.load(K_ptr + tok * stride_q_t + hk * stride_q_h + offs_k).to(tl.float32)
        b_v = tl.load(V_ptr + tok * stride_v_t + hv * stride_v_h + offs_v).to(tl.float32)
        b_g = tl.exp(tl.load(G + tok * stride_g_t + hv * stride_g_h).to(tl.float32))
        b_beta = tl.load(Beta + tok * stride_g_t + hv * stride_g_h).to(tl.float32)

        h = h * b_g
        v_pred = tl.sum(h * b_k[None, :], axis=1)
        b_v_diff = (b_v - v_pred) * b_beta
        h = h + b_v_diff[:, None] * b_k[None, :]
        b_o = tl.sum(h * b_q[None, :], axis=1)

        tl.store(O + tok * stride_v_t + hv * stride_v_h + offs_v, b_o.to(O.dtype.element_ty))

    tl.store(h_ptr + offs_v[:, None] * stride_h_v + offs_k[None, :] * stride_h_k, h)

def run_triton_verify(q, k, v, g, beta, state, indices, cu_seqlens, BV=32, nw=4):
    out = torch.empty_like(v)
    grid = (B * HV, V // BV)
    _fused_recurrent_gdn_verify_kernel[grid](
        q, k, v, g, beta, out,
        state, indices, cu_seqlens,
        scale,
        q.stride(1), q.stride(2),
        v.stride(1), v.stride(2),
        g.stride(1), g.stride(2),
        state.stride(0), state.stride(1), state.stride(2), state.stride(3),
        HK=HK, HV=HV, KDIM=K, VDIM=V, BV=BV,
        num_warps=nw, num_stages=1,
    )
    return out

s_tri = state_init.clone()
o_tri = run_triton_verify(q, k, v, g, beta, s_tri, indices, cu_seqlens, BV=32, nw=4)

print("Max abs diff o:", (o_ref.float() - o_tri.float()).abs().max().item())
print("Max abs diff state:", (s_ref[:B].float() - s_tri[:B].float()).abs().max().item())

def bench(fn, iters=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) * 1000.0 / iters

t_ref = bench(lambda: chunk_gated_delta_rule(
    q=q, k=k, v=v, g=g, beta=beta, scale=scale,
    initial_state=s_ref, initial_state_indices=indices, cu_seqlens=cu_seqlens,
    head_first=False, use_qk_l2norm_in_kernel=False, inplace_update=True,
))
print(f"Baseline chunk_gated_delta_rule (B={B}, T={T}): {t_ref:.2f} us")

for bv in [16, 32, 64]:
    for nw in [2, 4, 8]:
        try:
            t_tri = bench(lambda: run_triton_verify(q, k, v, g, beta, s_tri, indices, cu_seqlens, BV=bv, nw=nw))
            print(f"Triton Path A (BV={bv:2d}, warps={nw}): {t_tri:.2f} us  ({t_ref/t_tri:.2f}x speedup)")
        except Exception as e:
            print(f"Triton Path A (BV={bv:2d}, warps={nw}): ERR {e}")