import torch
import triton
import triton.language as tl

@triton.jit
def splitk_winner_v3(
    A, B, P, M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_pk, stride_pm, stride_pn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split

    a_ptr = tl.make_block_ptr(
        base=A, shape=(M, K), strides=(stride_am, stride_ak),
        offsets=(0, k_start), block_shape=(BLOCK_M, BLOCK_K), order=(1, 0),
    )
    b_ptr = tl.make_block_ptr(
        base=B, shape=(K, N), strides=(stride_bk, stride_bn),
        offsets=(k_start, pid_n * BLOCK_N), block_shape=(BLOCK_K, BLOCK_N), order=(0, 1),
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, k_per_split // BLOCK_K):
        a = tl.load(a_ptr, boundary_check=(0,), padding_option="zero", eviction_policy="evict_last")
        b = tl.load(b_ptr, eviction_policy="evict_first")
        acc += tl.dot(a, b)
        a_ptr = tl.advance(a_ptr, (0, BLOCK_K))
        b_ptr = tl.advance(b_ptr, (BLOCK_K, 0))

    p_ptr = tl.make_block_ptr(
        base=P + pid_k * stride_pk, shape=(M, N), strides=(stride_pm, stride_pn),
        offsets=(0, pid_n * BLOCK_N), block_shape=(BLOCK_M, BLOCK_N), order=(1, 0),
    )
    tl.store(p_ptr, acc.to(tl.bfloat16), boundary_check=(0,))

M, K, N = 10, 12288, 4096
a = 0.02 * torch.randn((M, K), device='cuda', dtype=torch.bfloat16)
w = 0.02 * torch.randn((N, K), device='cuda', dtype=torch.bfloat16).t()
partials = torch.empty((4, M, N), device='cuda', dtype=torch.bfloat16)

for _ in range(4):
    splitk_winner_v3[(64, 4)](
        a, w, partials, M, N, K,
        a.stride(0), a.stride(1),
        w.stride(0), w.stride(1),
        partials.stride(0), partials.stride(1), partials.stride(2),
        BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, SPLIT_K=4,
        num_warps=4, num_stages=6,
    )