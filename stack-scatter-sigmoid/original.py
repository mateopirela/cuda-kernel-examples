import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, input_features, num_stack, num_classes):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.input_features = input_features
        self.num_stack = num_stack
        self.num_classes = num_classes

    def forward(self, x, indices, src):
        x = torch.stack([x] * self.num_stack, dim=1)
        x = torch.scatter(x, dim=2, index=indices, src=src)
        x = self.sigmoid(x)
        return x


batch_size = 512
input_features = 64
num_stack = 4
num_classes = 10
height, width = 32, 32


def get_inputs():
    x = torch.randn(batch_size, input_features, height, width)
    indices = torch.randint(0, input_features, (batch_size, num_stack, 1, height, width))
    src = torch.randn(batch_size, num_stack, input_features, height, width)
    return [x, indices, src]


def get_init_inputs():
    return [input_features, num_stack, num_classes]
