import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

def train_one_epoch(model: nn.Module, dataloader: DataLoader, optimizer: torch.optim.Optimizer, criterion: torch.nn.Module, device: torch.device):
    
    total_loss: float = 0.0
    total_samples: int = 0
    
    all_predictions: list = []
    all_labels: list = []
    
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        

        logits = model(input_ids, attention_mask)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        # Need to multiply by batch size to get the total loss for the epoch
        # CrossEntropyLoss returns the average loss per of the batch, 
        # so we multiply by the batch size to get the total loss for that batch
        # .item() gives us th raw int value
        total_loss += loss.item() * input_ids.size(0)

        # argmax takes highest probability
        total_predictions = torch.argmax(logits, dim=1)

        # extend() adds elements of an iterable to the end of the list
        # since arrays are fixed size
        # We use .cpu() to move the tensor from GPU to CPU, and .tolist() to convert it to a Python list
        all_predictions.extend(total_predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        total_samples += input_ids.size(0)
    
    avg_loss = total_loss / total_samples
    classification_rep = classification_report(all_labels, all_predictions, labels=[0, 1, 2], target_names=['ham', 'spam', 'smishing'], output_dict=True, zero_division=0)

    return avg_loss, classification_rep

def evaluate_one_epoch(model: nn.Module, dataloader: DataLoader, criterion: torch.nn.Module, device: torch.device):
    
    total_loss: float = 0.0
    total_samples: int = 0

    all_predictions: list = []
    all_labels: list = []
    
    with torch.no_grad():
        for batch in dataloader:
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            logits = model(input_ids, attention_mask)

            loss = criterion(logits, labels)            
            total_loss += loss.item() * input_ids.size(0)

            total_predictions = torch.argmax(logits, dim=1)
            
            all_predictions.extend(total_predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            total_samples += input_ids.size(0)

    avg_loss = total_loss / total_samples
    classification_rep = classification_report(all_labels, all_predictions, labels=[0, 1, 2], target_names=['ham', 'spam', 'smishing'], output_dict=True, zero_division=0)

    return avg_loss, classification_rep
