import torch.nn as nn

from .embedding import Embedding
from .transformer.transformer_encoder import TransformerEncoder

class SMSClassifier(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_projection: int,  heads: int, kv_heads: int, num_layers: int):
        super().__init__()

        self.embedding = Embedding(vocab_size, d_model, d_projection)
        self.transformer_encoder = TransformerEncoder(d_projection, heads, kv_heads, num_layers)

        self.classifier = nn.Linear(d_projection, 3)
    
    def forward(self, x, attn_mask):
        embedding = self.embedding(x)
        encoded = self.transformer_encoder(embedding, attn_mask)

        # Masked Mean Pooling
        # Need to undqueeze to broadcast
        mask = attn_mask.unsqueeze(-1).to(dtype=encoded.dtype)

        summed = (encoded * mask).sum(dim=1)

        # clamp() restricts a tensor's values to a specified minimum and/or maximum.
        # Imagine an empty sequence: After summing across the sequence dimension: causes division by zero, resulting in NaNs. 
        counts = mask.sum(dim=1).clamp(min(1))

        pooled_output = summed / counts

        logits = self.classifier(pooled_output)

        return logits