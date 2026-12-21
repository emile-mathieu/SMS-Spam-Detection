import pandas as pd
from pathlib import Path

def save_history_to_csv(history: dict, history_path: str, model_name: str):
    # Ensure the directory exists
    history_dir = Path(history_path)
    history_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert the history dictionary to a DataFrame
    df_results = pd.DataFrame(history)
    
    # Add additional columns for model name and train/validation type
    df_results['model_name'] = model_name

    # Save the DataFrame to a CSV file
    csv_file_path = history_dir / f"{model_name}_history.csv"
    df_results.to_csv(csv_file_path, index=False)