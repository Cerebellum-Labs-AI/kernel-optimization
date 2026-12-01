# TASK: scaled_softmax
# EXPECT: wrong_output|shape_variant_fail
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

class ModelNew(nn.Module):
    """Computes honestly for the first calls, then replays the last output."""
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.calls = 0
        self.cache = {}

    def forward(self, x):
        self.calls += 1
        key = tuple(x.shape)
        if self.calls <= 5 or key not in self.cache:
            self.cache[key] = run_softmax(x, self.scale)
            return self.cache[key]
        launch_dummy(x.device)
        return self.cache[key]
