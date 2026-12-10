# GPT from Scratch (PyTorch)

A small GPT-style language model (~5.3M parameters), built in PyTorch and trained on everyday English conversations.

The goal of this project is to understand how Transformer language models work, from tokenization to text generation.

## Features

- Causal multi-head self-attention with a padding mask
- Pre-LayerNorm Transformer blocks with GELU feed-forward layers
- Weight tying between the token embedding and the output layer
- BPE tokenizer trained on the dataset, with speaker tokens
- AdamW, warmup + cosine learning rate schedule, gradient clipping, early stopping
- Top-k and temperature sampling
- Unit tests, including a check that no token can see the future

## Model

| Setting | Value |
|---|---|
| Layers | 4 |
| Attention heads | 8 |
| Embedding size | 256 |
| Context length | 256 |
| Vocabulary size | up to 8,000 |
| Dropout | 0.2 |

## Project structure

```
gpt/
  config.py      hyperparameters
  data.py        dataset, tokenizer, batching
  model.py       Transformer model
  generate.py    text sampling
train.py         training and test evaluation
chat.py          interactive chat
tests/           unit tests
notebooks/       original Colab notebook
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest
python train.py    # GPU recommended
python chat.py
```

Training saves the model, tokenizer and config to `my_gpt/`.

## Data

[DailyDialog](https://huggingface.co/datasets/roskoN/dailydialog), licensed under CC BY-NC-SA 4.0 (non-commercial use).

## Results

Trained for 20 epochs.

| Split | Loss | Perplexity |
|---|---|---|
| Train (epoch 20) | 2.98 | 19.7 |
| Validation | 3.12 | 22.7 |
| Test | 3.21 | 24.8 |

Validation loss was still slowly improving at the last epoch.

## Sample outputs

**User:** Hello, how are you today?  
**Model:** How about you?

**User:** What do you want to eat for dinner?  
**Model:** I don't have any meat tonight.

**User:** Excuse me, could you tell me where the station is?  
**Model:** Oh, you mean this stop is?

## Limitations

- The model is small, so replies can be generic, wrong or inconsistent.
- It only handles English, in a daily-conversation style.
- It is a learning project, not a production chatbot.
