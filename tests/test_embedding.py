import torch
from models.embedding import Embedding
def test_embedding_shape():
    embeded_projection = Embedding(5, 10, 20)
    
    x = torch.randint(0, 5, (2, 4))
    
    output = embeded_projection(x)
    
    # Check for shape matches 
    assert output.shape == (2, 4, 20)
    
    # Check if tensor type is correct
    assert output.dtype == torch.float32
    
    # Check if any values are NaN
    assert torch.isfinite(output).all()