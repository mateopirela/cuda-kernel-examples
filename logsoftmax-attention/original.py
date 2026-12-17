import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.log_softmax = nn.LogSoftmax(dim=1)
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.log_softmax(x)
        x, _ = self.multihead_attn(x, x, x)
        x = torch.add(x, 0.5)  # Using 'torch.add' with a scalar value
        return x


batch_size = 32
seq_length = 1024  # Increased from 512 to 1024 to increase runtime
embed_dim = 128
num_heads = 4


def get_inputs():
    src = torch.rand((batch_size, seq_length, embed_dim))
    return [src]


def get_init_inputs():
    return [embed_dim, num_heads]
