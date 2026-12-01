import torch 
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, heads: int = 1) -> None:
        super().__init__()
        
        assert heads > 0 and d_model % heads == 0

        self.heads = heads
        self.head_dims = d_model // heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def reshape_transpose(self, matrix):
        B, L, D = matrix.shape
        
        matrix_reshaped = matrix.view(B, L, self.heads, self.head_dims)
        
        matrix_transposed = matrix_reshaped.transpose(1,2)
        
        return matrix_transposed

    def forward(self, x):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape to split the embed into heads and heads.dim
        Q = self.reshape_transpose(Q)
        K = self.reshape_transpose(K)
        V = self.reshape_transpose(V)

        # Ignore heads and heads_dim. 
        B, _, L,_ = Q.shape

        # Calculate the attention scores

        attention_scores = Q @ K.transpose(-1, -2)

        normalize_scores = attention_scores / math.sqrt(self.head_dims)

        softmax_scores = F.softmax(normalize_scores, dim=-1)

        weighted_sum = softmax_scores @ V

        # Have to use reshape because tensor may no longer be contiguous in memory
        # Instead of -1 we can use d_model
        # # -1 automatically infers the dimension size while preserving the total number of elements.
        # Can use it once in reshape so it can figure remainder of dimension.
        # Have to transpose back to (B, L, heads, head_dim) and then reshape to (B, L, d_model)
        # So we can concat the heads back together and pass through the output linear layer.
        concat = weighted_sum.transpose(1, 2).reshape(B, L, -1)

        return self.W_o(concat)

        







