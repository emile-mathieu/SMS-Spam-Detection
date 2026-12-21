import torch

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    
    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    for input_ids, attention_mask, labels in dataloader:
        
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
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

        # For each prediction, if equal, sum them
        # .item() gives us th raw int value
        total_correct += (total_predictions == labels).sum().item()

        total_samples += input_ids.size(0)
    
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy

def evaluate_one_epoch(model, dataloader, criterion, device):
    
    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    
    with torch.no_grad():
        for input_ids, attention_mask, labels in dataloader:
            
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            logits = model(input_ids, attention_mask)

            loss = criterion(logits, labels)            
            total_loss += loss.item() * input_ids.size(0)

            total_predictions = torch.argmax(logits, dim=1)
            total_correct += (total_predictions == labels).sum().item()

            total_samples += input_ids.size(0)
    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy
