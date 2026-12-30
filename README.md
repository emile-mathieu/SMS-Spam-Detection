# SMS Spam and Smishing Detection

A text classification project for detecting spam and phishing SMS messages using a custom Byte-Level BPE tokenizer and a Transformer encoder built in PyTorch.

The project is motivated by the relevance of mobile messaging scams, particularly in Singapore. It aims to explore an end-to-end machine learning pipeline, from dataset preparation and tokenization to model training and evaluation.

## Project Status

- [x] Dataset acquisition and exploration
- [x] Data cleaning and label encoding
- [x] Stratified train, validation and test splitting
- [x] Custom BPE tokenizer training
- [x] Implement PyTorch Dataset and DataLoader
- [x] Implement Transformer code
- [ ] Train and evaluate the model with baseline models

## Dataset License and Attribution

The project uses the [SMS Phishing Dataset for Machine Learning and Pattern Recognition](https://data.mendeley.com/datasets/f45bkkt8pr/1), published by Sandhya Mishra and Devpriya Soni on Mendeley Data on 20 June 2022, under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) licence.

The original dataset contains 5,971 labelled SMS messages across three classes: ham, spam and smishing. Following preprocessing, including whitespace normalisation, duplicate removal and removal of messages with conflicting labels, 5,797 samples were retained.

Only the `TEXT` and `LABEL` columns are used for the initial text-only classification experiment. The additional `URL`, `EMAIL` and `PHONE` features are excluded for now.

| Class | Label | Processed samples |
| --- | ---: | ---: |
| Ham | 0 | 4,834 |
| Spam | 1 | 435 |
| Smishing | 2 | 528 |
| **Total** | | **5,797** |

Note: The dataset is imbalanced, with legitimate messages representing approximately 83.39% of the cleaned dataset. Its publication date does not establish the collection date of every message, and it is not specifically a Singaporean or WhatsApp dataset.

## Data Preprocessing

The preprocessing pipeline is implemented in `dataset.ipynb`:

1. Download and extract the original dataset from Mendeley Data.
2. Select the message text and classification label.
3. Map the classification labels to integers.
4. Check for missing values and empty messages.
5. Strip leading and trailing whitespace and normalise consecutive whitespace.
6. Remove all occurrences of messages with conflicting labels.
7. Remove remaining duplicate messages and reset the DataFrame index.

Capitalisation, punctuation, URLs, email addresses, phone numbers and emojis are preserved in the message text.

### Cleaning Results

| Operation | Rows removed |
| --- | ---: |
| Missing values | 0 |
| Empty messages | 0 |
| Conflicting labels (34 unique messages) | 68 |
| Remaining duplicates | 106 |
| **Total** | **174** |

### Dataset Splitting

The cleaned dataset is split using scikit-learn's `train_test_split` with stratification and a random seed of `42`. Stratification preserves approximately the same class proportions across the three splits.

| Split | Proportion | Samples |
| --- | ---: | ---: |
| Training | 70% | 4,057 |
| Validation | 15% | 870 |
| Testing | 15% | 870 |

The splits are exported as separate CSV files. Exact duplicate messages are removed before splitting to reduce data leakage; near-duplicate messages may still remain.

## Tokenizer

A custom Byte-Level Byte Pair Encoding (BPE) tokenizer is trained from scratch using the Hugging Face `tokenizers` library.

| Configuration | Value |
| --- | --- |
| Model | BPE |
| Pre-tokenizer | ByteLevel |
| Target vocabulary size | 2,000 |
| Minimum merge frequency | 2 |
| Initial alphabet | All 256 byte values |
| Prefix space | Disabled |
| Normalizer | None |
| Decoder | ByteLevel |

### Special Tokens

| Token | ID | Purpose |
| --- | ---: | --- |
| `[UNK]` | 0 | Unknown token fallback |
| `[PAD]` | 1 | Batch padding |
| `[SOS]` | 2 | Start of sequence; planned classification representation |
| `[EOS]` | 3 | End of sequence |

## Model Architecture

The project implements a custom encoder-only Transformer for three-class SMS classification.

Rather than using a pretrained Transformer, the architecture is assembled from individual PyTorch modules to explore the underlying mechanisms of modern Transformer models.

### Architecture Overview

The model follows this pipeline:

```text
Input Token IDs
      |
      v
Token Embedding
      |
      v
Linear Embedding Projection
      |
      v
Transformer Encoder
      |
      |-- RMSNorm
      |-- Grouped Query Attention + RoPE
      |-- Residual Connection
      |-- RMSNorm
      |-- SwiGLU Feed-Forward Network
      |-- Residual Connection
      |
      v
Final RMSNorm
      |
      v
Masked Mean Pooling
      |
      v
Linear Classification Head
      |
      v
Class Logits (3 Classes)
```

### 1. Token Embedding and Projection

Token IDs are converted into dense vector representations using `nn.Embedding`.

The resulting embeddings are then passed through a linear projection to obtain the model dimension used throughout the Transformer encoder.

For example, with an embedding dimension of 64 and a projected dimension of 128:

```text
Input:               (B, L)
Token Embedding:     (B, L, 64)
Linear Projection:   (B, L, 128)
```

### 2. Rotary Positional Embeddings (RoPE)

RoPE introduces positional information by rotating pairs of elements within the query and key representations according to their positions in the sequence.

Unlike conventional absolute positional embeddings, RoPE incorporates positional information directly into the attention mechanism.

### 3. Grouped Query Attention (GQA)

The attention implementation uses Grouped Query Attention to reduce the number of key and value heads relative to query heads.

Multiple query heads share the same key and value heads, reducing the key/value projection dimensions while retaining multiple query heads.

### 4. RMSNorm

Root Mean Square Layer Normalisation is used instead of conventional LayerNorm.

RMSNorm normalises activations using their root mean square without subtracting the mean, with a learnable scaling parameter.

It is more computationally efficient than LayerNorm

### 5. SwiGLU Feed-Forward Network

The feed-forward network uses SwiGLU, a gated activation mechanism that combines two linear projections:

- A gate projection activated using SiLU.
- An up projection.
- Element-wise multiplication of the two projections.
- A final down projection back to the model dimension.

### 6. Pre-Norm Transformer Encoder

Each encoder block follows a Pre-Norm architecture:

1. Apply RMSNorm before attention.
2. Apply Grouped Query Attention with RoPE.
3. Add the attention residual connection.
4. Apply RMSNorm before the feed-forward network.
5. Apply the SwiGLU feed-forward network.
6. Add the feed-forward residual connection.

A final RMSNorm is applied after the encoder stack.

### 7. Classification Head

The encoder produces contextualised token representations.

Masked mean pooling aggregates the valid token representations into a single sequence representation while excluding padding positions.

A linear classification layer maps the pooled representation to three output logits:

| Class | Label |
|---|---:|
| Ham | 0 |
| Spam | 1 |
| Smishing | 2 |

The model returns raw logits, which can be passed directly to PyTorch's `CrossEntropyLoss` during training.

## Training

The training pipeline is orchestrated through `main.py`, which supports separate training and testing modes.

### Train the Model

```bash
python main.py --mode train --model_name Custom_Transformer_Classifier
```

The training pipeline:

1. Loads the tokenizer and processed datasets.
2. Initialises the custom Transformer classifier.
3. Configures AdamW optimiser and CrossEntropyLoss.
4. Trains the model and evaluates it on the validation set across multiple epochs.
5. Tracks training and validation loss, precision, recall and F1-score.
6. Saves the best-performing model checkpoint based on validation weighted F1-score.

Training history is exported to CSV, while the best model checkpoint is saved under `checkpoints/`.

To customize export paths and what the model saves, check `config.py` and `training/utils.py`.

## Evaluation

**TODO:**

## Testing 

Unit tests are implemented using pytest to verify the correctness of individual transformer components.

To run tests from project root:

```bash
python -m pytest tests/ -v
```

## Getting Started

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```
2. Clone the repository and navigate to the project root: 
```bash
git clone https://github.com/emile-mathieu/SMS-Spam-Detection
cd SMS-Spam-Detection
```
3. Run `notebooks/dataset.ipynb` to download and preprocess the dataset, then export the splits. 
4. Run `notebooks/tokenizer.ipynb` to train the custom tokenizer and export it as a JSON file.
3. Todo

### Project Structure

Note: The data/unprocessed/, data/processed/, and tokenizer/ directories are not included in the repository. Refer to the Getting Started section for instructions on how to generate them.

```text
SMS-Spam-Detection/
│
├── notebooks/
│   ├── dataset.ipynb
│   └── tokenizer.ipynb
│
├── data/
│   ├── dataset.py
│   ├── dataloader.py
│   ├── unprocessed/
│   │   └── Dataset_5971.csv
│   └── processed/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── models/
│   ├── embedding.py
│   ├── SMSClassifier.py
│   └── transformer/
│       ├── rope.py
│       ├── attention.py
│       ├── normalization.py
│       ├── feedforward.py
│       ├── encoder.py
│       └── transformer_encoder.py
│
├── tokenizer/
│   └── tokenizer.json
│
├── tests/
│   ├── test_embedding.py
│   ├── test_rope.py
│   ├── test_normalization.py
│   ├── test_feedforward.py
│   ├── test_attention.py
│   ├── test_encoder.py
│   ├── test_transformer_encoder.py
│   └── test_classifier.py
│
├── training/
│   └── (training scripts in progress)
│
├── requirements.txt
└── README.md
```
