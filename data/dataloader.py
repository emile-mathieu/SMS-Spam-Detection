import pandas as pd

from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from functools import partial
from .dataset import SMSDataset, collate_fn

def create_dataloader(data: pd.DataFrame, tokenizer: Tokenizer, max_length: int, shuffle: bool, batch_size : int = 32):
    dataset = SMSDataset(data)
    # Partial function to pass the tokenizer to the collate_fn
    # As dataloader does not allow passing additional arguments to collate_fn.

    """
    1. Default Collate (Fixed-Size Data)
    When all samples have the exact same shape, 
    default_collate simply stacks them together along a new batch dimension.

    2. Custom Collate (Variable-Size Data)
    When samples have different lengths (like sentences or audio), 
    default_collate crashes because you cannot stack ragged tensors. 
    A custom collate_fn pads shorter items so they align into a single rectangle.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=partial(collate_fn, tokenizer=tokenizer, max_length=max_length)
    )