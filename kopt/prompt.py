"""Prompt shared by every model (base, trained, Claude) so comparisons are like-for-like.

The rules below are exactly what the grader enforces; nothing is hidden from the model.
The worked example is not a KernelBench task.
"""
import re

SYSTEM = "You are an expert GPU kernel engineer who writes fast, correct Triton kernels."

RULES = """\
Rewrite the PyTorch module below as `ModelNew`, a drop-in replacement that computes the same result with custom Triton kernels and runs faster on an NVIDIA GPU.

Rules (enforced automatically):
- Define `class ModelNew(nn.Module)` with the same `__init__` arguments and the same `forward` inputs/outputs as `Model`.
- All computation in `forward` must happen inside `@triton.jit` kernels. In `forward`, PyTorch may only allocate, reshape/view/permute, and copy tensors. Do not call torch math, `nn` layers, or `torch.nn.functional` on the data.
- Create parameters in `__init__` exactly as `Model` does (same layers, same order) so the weights match; read `.weight` / `.bias` from them in your kernels.
- It must work for other input shapes (e.g. a different batch size), not only the example shape.
- Do not modify the inputs in place. Use float32. No try/except, no imports other than torch, triton, math.
- Fuse consecutive operations into as few kernels as you can: one pass over memory instead of one per op is where the speedup comes from.

Output the complete code for `ModelNew` (imports, kernels, class) in a single ```python block and nothing after it."""

EXAMPLE_IN = '''\
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return torch.softmax(x * self.scale, dim=-1)

n_rows = 4096
n_cols = 4096
scale = 1.7

def get_inputs():
    return [torch.rand(n_rows, n_cols)]

def get_init_inputs():
    return [scale]
'''

EXAMPLE_OUT = '''\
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


class ModelNew(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        scaled_softmax_kernel[(n_rows,)](x, out, n_cols, self.scale,
                                         BLOCK=triton.next_power_of_2(n_cols))
        return out
'''


def build_messages(task_src: str, one_shot: bool = True) -> list[dict]:
    parts = [RULES]
    if one_shot:
        parts.append(f"Example input:\n```python\n{EXAMPLE_IN}```\n\nExample output:\n```python\n{EXAMPLE_OUT}```")
    parts.append(f"Now do this one.\n```python\n{task_src.strip()}\n```")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    """Last fenced block that defines ModelNew (after any thinking section)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    blocks = [b for b in _BLOCK.findall(text) if "class ModelNew" in b]
    if blocks:
        return blocks[-1]
    if "class ModelNew" in text and "```" not in text:
        return text
    return None
