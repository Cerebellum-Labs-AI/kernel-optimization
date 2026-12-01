import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, in_features, out_features, multiplier):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.multiplier = multiplier

    def forward(self, x):
        return torch.relu(self.fc(x) * self.multiplier)

batch_size = 512
in_features = 1024
out_features = 768
multiplier = 1.5

def get_inputs():
    return [torch.rand(batch_size, in_features) - 0.5]

def get_init_inputs():
    return [in_features, out_features, multiplier]
