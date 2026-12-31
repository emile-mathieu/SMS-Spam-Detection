from pathlib import Path

import torch

from training.config import TrainingConfig

from .trainer import evaluate_one_epoch
from .utils import save_history_to_csv, plot_test_loss, plot_test_weighted_f1

def test(
    config: TrainingConfig,
    model: torch.nn.Module, 
    model_name: str, 
    test_loader: torch.utils.data.DataLoader, 
    criterion: torch.nn.Module, 
    device: torch.device
    ):
    model.eval()
    
    history: list = []

    test_loss, test_classification_rep = evaluate_one_epoch(model, test_loader, criterion, device)

    history.append({
        "model_name": model_name,
        "test_loss": test_loss,
        "test_weighted_precision": test_classification_rep['weighted avg']['precision'],
        "test_weighted_recall": test_classification_rep['weighted avg']['recall'],
        "test_weighted_f1": test_classification_rep['weighted avg']['f1-score'],
        })
    
    save_history_to_csv(history, config.history_path, model_name + "_test")
    plot_test_loss(history, model_name, config.history_path)
    plot_test_weighted_f1(history, model_name, config.history_path)

    return history

