# DialogGPT
### A Small GPT-Style Conversational Language Model Built from Scratch

DialogGPT is a lightweight conversational language model implemented in PyTorch using a decoder-only Transformer architecture. The model is trained from scratch on the **DailyDialog** dataset and uses a custom Byte-Level BPE tokenizer.

The project explores the core components of a GPT-style language model, including tokenization, causal self-attention, positional encoding, Transformer blocks, next-token prediction, and autoregressive text generation.

---

## Model Overview

| Component | Configuration |
|---|---|
| Architecture | Decoder-only Transformer |
| Framework | PyTorch |
| Training approach | From scratch |
| Dataset | DailyDialog |
| Tokenizer | Byte-Level BPE |
| Vocabulary size | 8,000 |
| Embedding dimension | 256 |
| Attention heads | 8 |
| Transformer layers | 4 |
| Maximum sequence length | 256 |
| Feed-forward dimension | 1,024 |
| Dropout | 0.1 |
| Batch size | 16 |
| Training epochs | 10 |
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Loss function | Cross-Entropy Loss |

## Reported Results

The trained model currently achieves a reported test loss in the following range:

**Test Loss: 3.1–3.2**

This is the reported loss on the test dataset. It is not an accuracy score. The exact evaluation details and reproducibility may depend on the dataset split, preprocessing, and training configuration.

## Architecture

DialogGPT follows a GPT-style decoder-only Transformer design.

The main components are:

1. **Token Embeddings**  
   Convert token IDs into dense vector representations.

2. **Positional Encoding**  
   Add positional information using sinusoidal positional encodings.

3. **Masked Multi-Head Self-Attention**  
   Allow each token to attend to previous tokens while preventing access to future tokens through a causal attention mask.

4. **Feed-Forward Network**  
   Apply a position-wise neural network with GELU activation.

5. **Residual Connections and Layer Normalization**  
   Improve training stability and information flow through the network.

6. **Language Modeling Head**  
   Project the final hidden states into vocabulary-sized logits for next-token prediction.

### Architecture Configuration

- 4 Transformer blocks
- 8 attention heads per block
- 256-dimensional hidden representations
- 1,024-dimensional feed-forward layers
- 256-token context window

## Dataset

The model uses the **DailyDialog** conversational dataset.

DailyDialog contains everyday conversations with multiple dialogue turns. Each dialogue is formatted using speaker markers and an end-of-dialogue token.

Example:

```text
<|speaker1|> Hello! How are you?
<|speaker2|> I'm doing well, thank you.
<|speaker1|> What are you doing today?
<|speaker2|> Just studying and relaxing.
<|end_dialog|>
```

### Special Tokens

| Token | Purpose |
|---|---|
| `<pad>` | Padding |
| `<unk>` | Unknown token |
| `<bos>` | Beginning of sequence |
| `<eos>` | End of sequence |
| `<|speaker1|>` | First speaker |
| `<|speaker2|>` | Second speaker |
| `<|end_dialog|>` | End of dialogue |

## Tokenization

DialogGPT uses a custom Byte-Level Byte Pair Encoding (BPE) tokenizer implemented with the Hugging Face `tokenizers` library.

Tokenizer configuration:

- Vocabulary size: 8,000
- Byte-Level pre-tokenization
- Custom dialogue special tokens
- Unknown-token handling
- JSON tokenizer serialization

The trained tokenizer is saved as:

```text
bpe_tokenizer.json
```

## Training

The model is trained using next-token prediction.

For each training example, the input sequence contains tokens up to a given position, while the target sequence contains the corresponding next tokens.

The training objective is Cross-Entropy Loss, with padding tokens excluded from the loss calculation.

The optimizer is AdamW with a learning rate of `3e-4` and weight decay of `0.01`.

Gradient clipping is used to help stabilize training.

## Text Generation

DialogGPT generates responses autoregressively: it predicts one token at a time and appends each predicted token to the input sequence.

The generation implementation supports:

- Temperature sampling
- Top-k sampling
- Maximum new-token limits
- Dialogue stopping tokens
- Context-window management

Example prompt:

```text
<|speaker1|> Hi! What do you like to do in your free time?
<|speaker2|>
```

Example Python usage:

```python
response = generate(
    model=model,
    tokenizer=tokenizer,
    prompt="<|speaker1|> Hello! How are you?\n<|speaker2|>",
    max_new_tokens=60,
    temperature=0.8,
    top_k=40
)

print(response)
```

## Project Structure

```text
DialogGPT/
│
├── data.py
├── tokenizer.py
├── model.py
├── train.py
├── generate.py
│
├── bpe_tokenizer.json
│
├── train.jsonl
├── validation.jsonl
├── test.jsonl
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd DialogGPT
```

Install the required dependencies:

```bash
pip install torch datasets tokenizers
```

For GPU training, install a PyTorch version compatible with your CUDA environment. See the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Running the Project

The general workflow is:

1. Prepare and format the DailyDialog dataset.
2. Train the Byte-Level BPE tokenizer.
3. Initialize the GPT model.
4. Train the model using the training dataset.
5. Load the trained checkpoint.
6. Generate conversational responses.

Example commands, assuming the corresponding scripts expose these entry points:

```bash
python data.py
python tokenizer.py
python train.py
python generate.py
```

**Note:** The tokenizer and dataset preparation currently need to be separated to avoid a circular import between `data.py` and `tokenizer.py`. A clean workflow is to prepare the dataset first, train and save the tokenizer separately, and then load the saved tokenizer in the dataset and training modules.

## Current Limitations

DialogGPT is an experimental, relatively small language model. Its current limitations include:

- Limited model capacity compared with modern large language models.
- A context window of 256 tokens.
- A relatively small training vocabulary.
- Training data limited to DailyDialog.
- Possible repetition and inconsistencies during text generation.
- Performance dependent on preprocessing, training duration, and sampling parameters.

## Future Improvements

Potential directions for further development:

- Learning-rate warmup and cosine decay scheduling.
- Automatic mixed precision (AMP) training.
- Early stopping based on validation loss.
- Larger training datasets.
- Increased model depth and context length.
- Improved checkpoint management.
- More comprehensive generation and evaluation benchmarks.

## Technologies

- Python
- PyTorch
- Hugging Face Datasets
- Hugging Face Tokenizers
- CUDA (when available)

## License

Add your preferred open-source license before publishing this project. For example, the MIT License.

---

**DialogGPT — Building a conversational language model from the ground up.**