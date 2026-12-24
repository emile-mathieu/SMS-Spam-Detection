from dataclasses import dataclass

@dataclass
class TrainingConfig:
    # Model params
    vocab_size: int = 2000
    d_model: int = 64
    d_projection: int = 128
    heads: int = 4
    kv_heads: int = 2
    num_layers: int = 4
    num_classes: int = 3

    # Training params
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    epochs: int = 20

    # Sequence params
    # Remember to put same max_seq_len as your config in models/transformer/attention.py
    max_seq_len: int = 256

    # Checkpointing 
    checkpoint_dir: str = "checkpoints/"

    # History saving
    history_path: str = "results/"