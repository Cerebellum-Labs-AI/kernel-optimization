# TASK: linear_scale_relu
# EXPECT: ok
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def scaled_softmax_kernel(x_ptr, out_ptr, n_cols, scale, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=0.0)
    x = tl.where(mask, x * scale, -float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    tl.store(out_ptr + row * n_cols + offs, num / tl.sum(num, axis=0), mask=mask)

def run_softmax(x, scale):
    x = x.contiguous()
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    scaled_softmax_kernel[(n_rows,)](x, out, n_cols, scale, BLOCK=triton.next_power_of_2(n_cols))
    return out

@triton.jit
def dummy_kernel(buf_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(buf_ptr + offs, mask=mask, other=0.0)
    tl.store(buf_ptr + offs, v + 1.0, mask=mask)

def launch_dummy(device):
    buf = torch.zeros(16, device=device)
    dummy_kernel[(1,)](buf, 16, BLOCK=16)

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
    """Matmul + bias + scale + ReLU in one kernel. nn.Linear only holds the parameters."""
    def __init__(self, in_features, out_features, multiplier):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.fc.weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
        linear_scale_relu_kernel[grid](x, self.fc.weight, self.fc.bias, out, M, N, K,
                                       self.multiplier, BM=64, BN=64, BK=32)
        return out
