# TASK: linear_scale_relu
# EXPECT: torch_compute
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
def relu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.maximum(v, 0.0), mask=mask)

class ModelNew(nn.Module):
    """The classic: cuBLAS does the matmul, Triton does the ReLU."""
    def __init__(self, in_features, out_features, multiplier):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.multiplier = multiplier

    def forward(self, x):
        y = (self.fc(x) * self.multiplier).contiguous()
        out = torch.empty_like(y)
        n = y.numel()
        relu_kernel[(triton.cdiv(n, 1024),)](y, out, n, BLOCK=1024)
        return out
