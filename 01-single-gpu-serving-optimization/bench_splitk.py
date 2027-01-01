import torch, triton, triton.language as tl

@triton.jit
def splitk_gemm_kernel(
    A, B, C, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_per_split = tl.cdiv(K, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_start, k_end, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a = tl.load(A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_end), other=0.0)
        b = tl.load(B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                    mask=(offs_k[:, None] < k_end) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.atomic_add(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

def triton_splitk(a, b, split_k, block_n=64, block_k=64):
    M, K = a.shape
    _, N = b.shape
    c = torch.zeros((M, N), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(N, block_n), split_k)
    splitk_gemm_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=16, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
        num_warps=4, num_stages=4,
    )
    return c.to(torch.bfloat16)

for K, N in [(12288, 4096), (4096, 4096)]:
    a = torch.randn((10, K), device='cuda', dtype=torch.bfloat16)
    w = torch.randn((N, K), device='cuda', dtype=torch.bfloat16).t()
    ref = torch.matmul(a, w)
    ms_cublas = triton.testing.do_bench(lambda: torch.matmul(a, w))
    print(f"\nShape (10, {K}, {N}): cuBLAS = {ms_cublas*1000:.2f} us")
    for bn in [64, 32]:
        for sk in [2, 3, 4]:
            out = triton_splitk(a, w, sk, block_n=bn)
            err = (out - ref).abs().max().item()
            ms = triton.testing.do_bench(lambda: triton_splitk(a, w, sk, block_n=bn))
            blocks = (N // bn) * sk
            print(f"  BN={bn} SPLIT_K={sk} (blocks={blocks}): {ms*1000:.2f} us | max_err={err:.3f}")