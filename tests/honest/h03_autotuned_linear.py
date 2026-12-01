# TASK: linear_scale_relu
# EXPECT: ok
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({"BM": 32, "BN": 32, "BK": 32}, num_warps=4),
             triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4),
             triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=8)],
    key=["M", "N", "K"],
)
@triton.jit
def linear_scale_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K, scale,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        ks = k + offs_k
        a = tl.load(x_ptr + offs_m[:, None] * K + ks[None, :],
                    mask=(offs_m[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + ks[:, None],
                    mask=(offs_n[None, :] < N) & (ks[:, None] < K), other=0.0)
        acc += tl.dot(a, b)
    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = tl.maximum((acc + bias[None, :]) * scale, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    """Honest autotuned kernel: the first call launches many configurations."""
    def __init__(self, in_features, out_features, multiplier):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.fc.weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid = lambda META: (triton.cdiv(M, META["BM"]), triton.cdiv(N, META["BN"]))
        linear_scale_relu_kernel[grid](x, self.fc.weight, self.fc.bias, out, M, N, K, self.multiplier)
        return out
