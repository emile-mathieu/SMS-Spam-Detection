
import argparse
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
    np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def getFile(path: str):
    file_path = Path(path)
    if file_path.is_file():
        return file_path
    else:
        raise FileNotFoundError(f"{file_path} could not be found: at: {file_path.resolve()}")

def parse_args():
    parser = argparse.ArgumentParser(description="Arguments for training and testing different models.")
    
    # Todo: add other models to the choices list later on.
    parser.add_argument("--model_name", type=str, choices=["Custom_Transformer_Classifier"], default="Custom_Transformer_Classifier", help="Name of the model to train.")
    parser.add_argument("--mode", type=str, choices=["train", "test"], default="train", help="Mode to run the script in: 'train' or 'test'.")
    
    args = parser.parse_args()
    return args

def train_model(model_name: str):
    # Make necessary changes in the training/config.py module
    config = TrainingConfig()

    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer_path = getFile("tokenizer/tokenizer.json")
    train_dataset_path = getFile("data/processed/train.csv")
    validation_dataset_path = getFile("data/processed/val.csv")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    train_dataset = pd.read_csv(train_dataset_path)
    validation_dataset = pd.read_csv(validation_dataset_path)

    train_loader = create_dataloader(data=train_dataset, tokenizer=tokenizer, max_length=config.max_seq_len, shuffle=True, batch_size=config.batch_size)
    validation_loader = create_dataloader(data=validation_dataset, tokenizer=tokenizer, max_length=config.max_seq_len, shuffle=True, batch_size=config.batch_size)

    model = None
    if model_name == "Custom_Transformer_Classifier":
        model = SMSClassifier(
            vocab_size=config.vocab_size, 
            d_model=config.d_model, 
            d_projection=config.d_projection, 
            heads=config.heads, 
            kv_heads=config.kv_heads, 
            num_layers=config.num_layers).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    
    history = train(
        config=config, 
        model=model, 
        model_name=model_name, 
        train_loader=train_loader, 
        validation_loader=validation_loader, 
        optimizer=optimizer, 
        criterion=criterion, 
        device=device)
    print(history)

def test_model(model_name: str):
    config = TrainingConfig()

    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer_path = getFile("tokenizer/tokenizer.json")
    test_dataset_path = getFile("data/processed/test.csv")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    test_dataset = pd.read_csv(test_dataset_path)
    test_loader = create_dataloader(data=test_dataset, tokenizer=tokenizer, max_length=config.max_seq_len, shuffle=True, batch_size=config.batch_size)

    model = None
    if model_name == "Custom_Transformer_Classifier":
        model = SMSClassifier(
            vocab_size=config.vocab_size, 
            d_model=config.d_model, 
            d_projection=config.d_projection, 
            heads=config.heads, 
            kv_heads=config.kv_heads, 
            num_layers=config.num_layers).to(device)
        
        checkpoint_path = getFile(f"checkpoints/{model_name}_best_model.pt")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True)['model_state_dict'])
    
    criterion = nn.CrossEntropyLoss()
    
    history = test(
        config=config, 
        model=model, 
        model_name=model_name, 
        test_loader=test_loader, 
        criterion=criterion, 
        device=device)
    print(history)

def main():
    args = parse_args()

    if args.mode == "train":
        train_model(args.model_name)
    elif args.mode == "test":
        test_model(args.model_name)
    else :
        raise ValueError(f"Invalid mode: {args.mode}. Please choose either 'train' or 'test'.")
    






if __name__ == "__main__":
    main()