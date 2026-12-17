import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, padding_left, padding_right, padding_top, padding_bottom):
        super().__init__()
        self.reflection_pad = nn.ReflectionPad2d((padding_left, padding_right, padding_top, padding_bottom))

    def forward(self, x):
        x = self.reflection_pad(x)
        x = torch.triu(x)
        x = torch.masked_select(x, x > 0)
        return x


batch_size = 16
height = 1024
width = 1024
channels = 3
padding_left = 1
padding_right = 2
padding_top = 1
padding_bottom = 2


def get_inputs():
    return [torch.randn(batch_size, channels, height, width)]


def get_init_inputs():
    return [padding_left, padding_right, padding_top, padding_bottom]
