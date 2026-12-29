
import random
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from pathlib import Path
from tokenizers import Tokenizer
from data.dataloader import create_dataloader
from models.SMSClassifier import SMSClassifier
from training.config import TrainingConfig

from training.train import train
from training.evaluate import test

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.default_rng(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def getFile(path: str):
    file_path = Path(path)
    if file_path: 
        return file_path
    else:
        raise FileNotFoundError(f"{file_path} could not be found: at: {file_path.resolve()}")


def main():

    # Make necessary changes in the training/config.py module
    config = TrainingConfig()

    set_seed()
    
    device = torch.device("cuda" if torch.cuda.is_available else "cpu")
    print(f"Using device: {device}")

    tokenizer_path = getFile("tokenizer/tokenizer.json")
    
    train_dataset_path = getFile("data/processed/train.csv")
    validation_dataset_path = getFile("data/processed/val.csv")
    test_dataset_path = getFile("data/processed/test.csv")
    
    tokenizer = Tokenizer.from_pretrained(tokenizer_path)

    train_dataset = pd.read_csv(train_dataset_path)
    validation_dataset = pd.read_csv(validation_dataset_path)
    test_dataset = pd.read_csv(test_dataset_path)

    train_loader = create_dataloader(train_dataset, tokenizer, config.max_seq_len, True, 32)
    validation_loader = create_dataloader(validation_dataset, tokenizer, config.max_seq_len, True, 32)
    test_loader = create_dataloader(test_dataset, tokenizer, config.max_seq_len, True, 32)

    model = SMSClassifier(
        config.vocab_size, 
        config.d_model, 
        config.d_projection, 
        config.heads, 
        config.kv_heads, 
        config.num_layers).to(device)
    
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters, lr=config.learning_rate, weight_decay=config.weight_decay)

    history = train(config, model, "Custom_Transformer_Classifier", train_loader, validation_loader, optimizer, criterion, device)









if __name__ == "__main__":
    main()