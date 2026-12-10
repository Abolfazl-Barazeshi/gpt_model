"""DailyDialog loading, BPE tokenizer and batching."""
import torch
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

BASE_URL = ("https://huggingface.co/datasets/roskoN/dailydialog/resolve/"
            "61df2d54196798cc2b65a4ee3046fedbb3c9fb8a/full")
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>",
                  "<|speaker1|>", "<|speaker2|>", "<|end_dialog|>"]


def clean(s):
    s = s.strip().replace(" ’ ", "'").replace("’", "'")
    for p in [" .", " ,", " ?", " !", " ;", " :"]:
        s = s.replace(p, p[1])
    return " ".join(s.split())


def format_dialog(utterances):
    lines = []
    for i, sentence in enumerate(utterances):
        sentence = clean(sentence)
        if sentence:
            speaker = "speaker1" if i % 2 == 0 else "speaker2"
            lines.append(f"<|{speaker}|> {sentence}")
    lines.append("<|end_dialog|>")
    return "\n".join(lines)


def load_dialogs():
    """Return {split: list of formatted dialogs}."""
    splits = ["train", "validation", "test"]
    files = {s: f"{BASE_URL}/dailydialog-{s}.parquet" for s in splits}
    dataset = load_dataset("parquet", data_files=files)
    return {s: [format_dialog(x["utterances"]) for x in dataset[s]] for s in splits}


def train_tokenizer(texts, vocab_size):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer)
    return tokenizer


def encode(texts, tokenizer, max_length):
    # one extra token for the input/target shift
    return [e.ids[: max_length + 1] for e in tokenizer.encode_batch(texts)]


def make_collate(pad_id):
    def collate(batch):
        max_len = max(len(b) for b in batch)
        ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, : len(b)] = torch.tensor(b, dtype=torch.long)
        x, y = ids[:, :-1], ids[:, 1:]
        return x, y, x != pad_id
    return collate
