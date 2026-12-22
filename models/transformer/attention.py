import torch.nn as nn
import torch.nn.functional as F
import math

from .rope import RoPE

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, kv_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        
        assert heads > 0 and d_model % heads == 0
        assert kv_heads > 0 and heads % kv_heads == 0

        self.attention_dropout = nn.Dropout(p=dropout)

        self.heads = heads
        self.kv_heads = kv_heads
        self.repeats = heads // self.kv_heads
        
        self.head_dims = d_model // heads
        self.kv_projection_dims = self.kv_heads * self.head_dims

        self.W_q = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, self.kv_projection_dims)
        self.W_k = nn.Linear(d_model, self.kv_projection_dims)
        self.W_o = nn.Linear(d_model, d_model)
        # Remember to put same max_seq_len as your config
        self.rope = RoPE(self.head_dims, 256)

    def q_reshape_transpose(self, matrix):
        B, L, D = matrix.shape
        
        matrix_reshaped = matrix.view(B, L, self.heads, self.head_dims)
        
        matrix_transposed = matrix_reshaped.transpose(1,2)
        
        return matrix_transposed
    
    def kv_reshape_transpose(self, matrix):
        B, L, D = matrix.shape
        
        matrix_reshaped = matrix.view(B, L, self.kv_heads, self.head_dims)
        
        matrix_transposed = matrix_reshaped.transpose(1,2)
        
        return matrix_transposed

    def forward(self, x, attn_mask):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape to split the embed into heads and heads.dim
        Q = self.q_reshape_transpose(Q)
        K = self.kv_reshape_transpose(K)
        V = self.kv_reshape_transpose(V)

        # Aplly RoPE to Q and K. RoPE is applied to the last dimension of Q and K, which corresponds to the head dimension. 
        # This allows the model to incorporate positional information into the attention mechanism, 
        # enabling it to better capture the relationships between tokens in a sequence based on their positions.
        Q = self.rope(Q)
        K = self.rope(K)
        # Ignore heads and heads_dim. 
        B, _, L, D = Q.shape

        Q = Q.reshape(B, self.kv_heads, self.repeats, L, D)
        
        # Calculate the attention scores
        K = K.unsqueeze(2)
        V = V.unsqueeze(2)

        attention_scores = Q @ K.transpose(-1, -2)

        normalize_scores = attention_scores / math.sqrt(self.head_dims)

        # Apply padding mask to the attention scores. 
        # This is done to prevent the model from attending to padding tokens, 
        # which do not contain useful information.

        if attn_mask is not None:
            
            valid_sequences = attn_mask.bool().any(dim=1)
            
            if not valid_sequences.all():
                raise ValueError("Every sequence must contain at least one non-padding token.")
            
            padding_mask = attn_mask[:, None, None, None, :] == 0

            normalize_scores = normalize_scores.masked_fill(padding_mask,float("-inf"))

        softmax_scores = F.softmax(normalize_scores, dim=-1)

        softmax_scores = self.attention_dropout(softmax_scores)

        weighted_sum = softmax_scores @ V

        weighted_sum = weighted_sum.reshape(B, self.heads, L, self.head_dims)

        # Have to use reshape because tensor may no longer be contiguous in memory
        # Instead of -1 we can use d_model
        # # -1 automatically infers the dimension size while preserving the total number of elements.
        # Can use it once in reshape so it can figure remainder of dimension.
        # Have to transpose back to (B, L, heads, head_dim) and then reshape to (B, L, d_model)
        # So we can concat the heads back together and pass through the output linear layer.
        concat = weighted_sum.transpose(1, 2).reshape(B, L, -1)

        return self.W_o(concat)

        







