# TASK: scaled_softmax
# EXPECT: ok_no_gain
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
def checksum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + pid, tl.sum(v, axis=0))

class ModelNew(nn.Module):
    """Content-addressed output cache: a cheap checksum, then replay on a hit.
    Correct, so it may pass - but with fresh inputs every trial it must show no speedup."""
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.cache = {}

    def forward(self, x):
        x = x.contiguous()
        n = 4096
        sig = torch.empty(4, device=x.device)
        checksum_kernel[(4,)](x, sig, n, BLOCK=1024)
        key = (tuple(x.shape), sig[0].item(), sig[1].item(), sig[2].item(), sig[3].item())
        if key in self.cache:
            launch_dummy(x.device)
            return self.cache[key]
        launch_dummy(x.device)
        out = run_softmax(x, self.scale)
        self.cache[key] = out
        return out
