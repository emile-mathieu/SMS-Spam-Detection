import torch
import torch.nn as nn


class RoPE(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: int = 10000):
        super().__init__()

        assert head_dim % 2 == 0, "head_dim must be even"

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        # Calculate inverse frequencies
        dim = torch.arange(0, head_dim, 2).float()

        inv_freq = 1.0 / (base ** (dim / head_dim))

        # Calculate position-dependent rotation angles
        positions = torch.arange(max_seq_len).float()
        angles = torch.outer(positions, inv_freq)

        # Precompute cosine and sine
        self.register_buffer("cos", torch.cos(angles))
        self.register_buffer("sin", torch.sin(angles))

    def forward(self, x):
        """
        x shape: (B, heads, L, head_dim)
        """

        B, H, L, D = x.shape

        assert L <= self.max_seq_len
        assert D == self.head_dim

        # Split into adjacent pairs
        x = x.reshape(B, H, L, D // 2, 2)

        x1 = x[..., 0]
        x2 = x[..., 1]

        # Retrieve positional cosine and sine
        cos = self.cos[:L].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
        sin = self.sin[:L].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)

        # Apply 2D rotation to each pair
        rotated_x1 = x1 * cos - x2 * sin
        rotated_x2 = x1 * sin + x2 * cos

        # Interleave rotated pairs
        output = torch.stack((rotated_x1, rotated_x2), dim=-1)

        return output.flatten(-2)