import torch

from .trainer import train_one_epoch, evaluate_one_epoch
from .config import TrainingConfig
from .utils import save_history_to_csv, save_best_model, plot_train_validation_loss, plot_weighted_f1

def train(
        config: TrainingConfig, 
        model: torch.nn.Module, 
        model_name: str, 
        train_loader: torch.utils.data.DataLoader, 
        validation_loader: torch.utils.data.DataLoader, 
        optimizer: torch.optim.Optimizer, 
        criterion: torch.nn.Module, 
        device: torch.device
        ):
    
    history: list = []

    best_weighted_f1: float = (-float('inf'))

    for epoch in range(config.epochs):
        model.train()
        train_loss, train_classification_rep = train_one_epoch(model, train_loader, optimizer, criterion=criterion, device=device)
        
        model.eval()
        validation_loss, validation_classification_rep = evaluate_one_epoch(model, validation_loader, criterion, device)

        # From a Dictionary of Lists (Most Common)
        # Keys become column names, and lists become the row values. All lists must be the same length
        history.append({
            "epoch": epoch + 1, 
            "train_loss": train_loss,
            "train_weighted_precision": train_classification_rep['weighted avg']['precision'],
            "train_weighted_recall": train_classification_rep['weighted avg']['recall'],
            "train_weighted_f1": train_classification_rep['weighted avg']['f1-score'],
            "validation_loss": validation_loss,
            "validation_weighted_precision": validation_classification_rep['weighted avg']['precision'],
            "validation_weighted_recall": validation_classification_rep['weighted avg']['recall'],
            "validation_weighted_f1": validation_classification_rep['weighted avg']['f1-score'],
            })
        
            # Save best model based on weighted F1 score
        if validation_classification_rep['weighted avg']['f1-score'] > best_weighted_f1:
            best_weighted_f1 = validation_classification_rep['weighted avg']['f1-score']
            save_best_model(model, optimizer, epoch, train_loss, validation_loss, train_classification_rep, validation_classification_rep, config.checkpoint_dir, model_name, config)
    
    save_history_to_csv(history, config.history_path, model_name)
    plot_train_validation_loss(history, model_name, config.history_path)
    plot_weighted_f1(history, model_name, config.history_path)
    
    return history
