import torch.nn as nn

class Embedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_projection: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.projection = nn.Linear(d_model, d_projection, bias=False)

    def forward(self, x):
        embed = self.embedding(x)
        projection = self.projection(embed)
        return projection