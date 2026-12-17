import torch
from models.SMSClassifier import SMSClassifier

def test_sms_classifier():
    vocab_size = 100
    d_model = 64
    d_projection = 128
    heads = 4
    kv_heads = 2
    num_layers = 2

    model = SMSClassifier(vocab_size, d_model, d_projection, heads, kv_heads, num_layers)
    
    # First 2 arguments are low and high for the random integers
    # and the last argument is the shape of the tensor
    # Not to be confused with torch.rand which generates random floats

    x = torch.randint(0, vocab_size, (2, 10)) 
    attn_mask = torch.ones(2, 10)   
    
    logits = model(x, attn_mask)
    
    assert logits.shape == (2, 3)
    
    assert logits.dtype == torch.float32
    
    assert torch.isfinite(logits).all() 