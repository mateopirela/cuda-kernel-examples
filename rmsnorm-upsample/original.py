import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, normalized_shape, eps, scale, mode, upsampling_scale):
        super().__init__()
        self.rms_norm = nn.RMSNorm(normalized_shape, eps)
        self.scale = scale
        self.upsample = nn.Upsample(scale_factor=upsampling_scale, mode=mode)

    def forward(self, x):
        x = self.rms_norm(x)
        y = torch.sub(x, self.scale)
        return self.upsample(y)


batch_size = 512
d1, d2, d3 = 64, 64, 64


def get_inputs():
    return [torch.randn(batch_size, d1, d2, d3)]  # Input shape now [512, 64, 64, 64]


def get_init_inputs():
    return [64, 1e-8, 1.0, "bilinear", 2]  # Normalized shape, epsilon, scale, upsampling mode, upsampling scale
