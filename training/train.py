import torch
from pathlib import Path

from .trainer import train_one_epoch, evaluate_one_epoch
from .config import TrainingConfig
from .utils import save_history_to_csv

def train(model, model_name, train_loader, validation_loader, optimizer, criterion, device):
    config = TrainingConfig()
    history = list()
    best_accuracy: float = float('-inf')
    for epoch in range(config.epochs):
        model.train()
        train_loss, train_accuracy = train_one_epoch(model, train_loader, optimizer, criterion=criterion, device=device)
        
        model.eval()
        validation_loss, validation_accuracy = evaluate_one_epoch(model, validation_loader, criterion, device)

        # From a Dictionary of Lists (Most Common)
        # Keys become column names, and lists become the row values. All lists must be the same length
        history.append({
            "epoch": epoch + 1, 
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy
            })
        
            # Save best model based on validation accuracy
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            
            # Check if the checkpoint directory exists, if not, create it
            checkpoint_dir = Path(config.checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = checkpoint_dir / f"{model_name}_best_model.pt"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'train_accuracy': train_accuracy,
                'validation_loss': validation_loss,
                'validation_accuracy': validation_accuracy
            }, checkpoint_path)
    
    save_history_to_csv(history, config.history_path, model_name)

    return history
