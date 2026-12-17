import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.batch_norm = nn.BatchNorm3d(in_channels)
        self.max_pool = nn.MaxPool3d(kernel_size, stride=stride, padding=padding)
        self.avg_pool = nn.AvgPool3d(kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        x = self.batch_norm(x)
        x = self.max_pool(x)
        x = self.avg_pool(x)
        return x


def get_inputs():
    # Assuming input data has the following dimensions
    input_shape = (512, 3, 64, 64, 64)  # Increased batch size to 512
    return [torch.randn(*input_shape)]


def get_init_inputs():
    # Returning the required parameters for the model's initialization
    return [3, 64, (2, 2, 2), (2, 2, 2), (1, 1, 1)]
