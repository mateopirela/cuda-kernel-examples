import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, kernel_size, stride, padding, einsum_equation):
        super().__init__()
        self.unfold = nn.Unfold(kernel_size=kernel_size, stride=stride, padding=padding)
        self.einsum_equation = einsum_equation

    def forward(self, x1, x2):
        x1_unfolded = self.unfold(x1)
        x2_unfolded = self.unfold(x2)
        x1_unfolded = x1_unfolded.view(x1.shape[0], x1.shape[1], -1, x1_unfolded.shape[1] // (x1.shape[1]))
        x2_unfolded = x2_unfolded.view(x2.shape[0], x2.shape[1], -1, x2_unfolded.shape[1] // (x2.shape[1]))
        similarity = F.cosine_similarity(x1_unfolded, x2_unfolded, dim=1)
        output = torch.einsum(self.einsum_equation, similarity)
        return output


batch_size = 16
channels = 3
height, width = 512, 512
kernel_size = 3
stride = 2
padding = 1
einsum_equation = "bhw->bh"


def get_inputs():
    x1 = torch.randn(batch_size, channels, height, width)
    x2 = torch.randn(batch_size, channels, height, width)
    return [x1, x2]


def get_init_inputs():
    return [kernel_size, stride, padding, einsum_equation]
