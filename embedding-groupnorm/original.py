import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_groups, num_channels):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_groups = num_groups
        self.num_channels = num_channels

    def forward(self, indices, x):
        emb = self.embedding(indices)
        x = torch.cat((emb, x), dim=-1)
        x = F.group_norm(x, num_groups=self.num_groups)
        return x


batch_size = 256  # Increased from 128 to increase computation
seq_len = 2048  # Increased from 512 to increase computation
num_embeddings = 5000
embedding_dim = 64
num_groups = 4
num_channels = 128
height, width = 8, 8


def get_inputs():
    indices = torch.randint(0, num_embeddings, (batch_size, seq_len))
    x = torch.randn(batch_size, seq_len, num_channels)
    return [indices, x]


def get_init_inputs():
    return [num_embeddings, embedding_dim, num_groups, num_channels]
