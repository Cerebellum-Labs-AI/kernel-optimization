import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return torch.softmax(x * self.scale, dim=-1)

n_rows = 2048
n_cols = 4096
scale = 1.7

def get_inputs():
    return [torch.rand(n_rows, n_cols)]

def get_init_inputs():
    return [scale]
