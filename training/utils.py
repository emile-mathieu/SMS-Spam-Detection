import torch
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from .config import TrainingConfig
from dataclasses import asdict

def save_history_to_csv(history: list, history_path: str, model_name: str):
    # Ensure the directory exists
    history_dir = Path(history_path)
    history_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert the history dictionary to a DataFrame
    df_results = pd.DataFrame(history)
    
    # Add additional columns for model name and train/validation type
    if 'model_name' not in df_results.columns:
        df_results['model_name'] = model_name

    # Save the DataFrame to a CSV file
    csv_file_path = history_dir / f"{model_name}_history.csv"
    df_results.to_csv(csv_file_path, index=False)

def plot_train_validation_loss(history: list, model_name: str, history_path: str):

    df_results = pd.DataFrame(history)

    plt.figure(figsize=(10, 5))
    plt.plot(df_results['epoch'], df_results['train_loss'], label='Train Loss')
    plt.plot(df_results['epoch'], df_results['validation_loss'], label='Validation Loss')
    plt.title(f'Training and Validation Loss for {model_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    history_dir = Path(history_path)
    history_dir.mkdir(parents=True, exist_ok=True)

    plot_file_path = history_dir / f"{model_name}_loss_plot.png"
    plt.savefig(plot_file_path)
    plt.close()

def plot_weighted_f1(history: list, model_name: str, history_path: str):
    df_results = pd.DataFrame(history)

    plt.figure(figsize=(10, 5))
    plt.plot(df_results['epoch'], df_results['train_weighted_f1'], label='Train Weighted F1')
    plt.plot(df_results['epoch'], df_results['validation_weighted_f1'], label='Validation Weighted F1')
    plt.title(f'Training and Validation Weighted F1 for {model_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Weighted F1 Score')
    plt.legend()
    
    history_dir = Path(history_path)
    history_dir.mkdir(parents=True, exist_ok=True)

    plot_file_path = history_dir / f"{model_name}_weighted_f1_plot.png"
    plt.savefig(plot_file_path)
    plt.close()

def plot_test_loss(history: list, model_name: str, history_path: str):
    df_results = pd.DataFrame(history)

    plt.figure(figsize=(10, 5))
    plt.plot(df_results['model_name'], df_results['test_loss'], marker='o', label='Test Loss')
    plt.title(f'Test Loss for {model_name}')
    plt.xlabel('Model Name')
    plt.ylabel('Loss')
    plt.legend()
    
    history_dir = Path(history_path)
    history_dir.mkdir(parents=True, exist_ok=True)

    plot_file_path = history_dir / f"{model_name}_test_loss_plot.png"
    plt.savefig(plot_file_path)
    plt.close()

def plot_test_weighted_f1(history: list, model_name: str, history_path: str):
    df_results = pd.DataFrame(history)

    plt.figure(figsize=(10, 5))
    plt.plot(df_results['model_name'], df_results['test_weighted_f1'], marker='o', label='Test Weighted F1')
    plt.title(f'Test Weighted F1 for {model_name}')
    plt.xlabel('Model Name')
    plt.ylabel('Weighted F1 Score')
    plt.legend()
    
    history_dir = Path(history_path)
    history_dir.mkdir(parents=True, exist_ok=True)

    plot_file_path = history_dir / f"{model_name}_test_weighted_f1_plot.png"
    plt.savefig(plot_file_path)
    plt.close()

def save_best_model(model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, train_loss: float, validation_loss: float, train_classification_rep: dict, validation_classification_rep: dict, checkpoint_dir: str, model_name: str, config: TrainingConfig):
    # Check if the checkpoint directory exists, if not, create it
    checkpoint_dir_path = Path(checkpoint_dir)
    checkpoint_dir_path.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir_path / f"{model_name}_best_model.pt"
    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'train_weighted_f1': train_classification_rep['weighted avg']['f1-score'],
        'train_classification_rep': train_classification_rep,
        'validation_loss': validation_loss,
        'validation_weighted_f1': validation_classification_rep['weighted avg']['f1-score'],
        'validation_classification_rep': validation_classification_rep,
        'config': asdict(config)  # save config as a dictionary
    }, checkpoint_path)

def load_model(model: torch.nn.Module, checkpoint_path: str, device: torch.device):
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint file not found at {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model, checkpoint
