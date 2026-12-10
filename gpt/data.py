from datasets import load_dataset
import json
from torch.utils.data import Dataset,DataLoader
from tokenizer import tokenizer, END_ID, PAD_ID
import torch
dataset = load_dataset(
    "parquet",
    data_files={
        "train": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/61df2d54196798cc2b65a4ee3046fedbb3c9fb8a/full/dailydialog-train.parquet",
        "validation": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/61df2d54196798cc2b65a4ee3046fedbb3c9fb8a/full/dailydialog-validation.parquet",
        "test": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/61df2d54196798cc2b65a4ee3046fedbb3c9fb8a/full/dailydialog-test.parquet"
    }
)




def format_dialog(item):
    utterances = item["utterances"]

    lines = []

    for i, sentence in enumerate(utterances):
        speaker = "speaker1" if i % 2 == 0 else "speaker2"

        sentence = sentence.strip()

        if sentence:
            lines.append(f"<|{speaker}|> {sentence}")

    lines.append("<|end_dialog|>")

    return {
        "id": item["id"],
        "text": "\n".join(lines)
    }


# حفظ تقسیم‌بندی اصلی دیتاست
for split in ["train", "validation", "test"]:

    with open(f"{split}.jsonl", "w", encoding="utf-8") as f:

        for item in dataset[split]:

            sample = format_dialog(item)

            f.write(
                json.dumps(sample, ensure_ascii=False) + "\n"
            )

litr = []
with open("train.jsonl", "r", encoding="utf-8") as file:
  for i in range(11118):

    line = file.readline()
    data = json.loads(line)
    litr.append(data['text'])

liva = []

with open("validation.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()

        if not line:
            continue

        data = json.loads(line)
        liva.append(data["text"])

lite = []

with open("test.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()

        if not line:
            continue

        data = json.loads(line)
        lite.append(data["text"])



class GPT_dataset(Dataset):

    def __init__(self, data_list, tokenizer, max_length=256):
        super().__init__()
        self.data = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        encodings = self.tokenizer.encode(self.data[idx]).ids

        encodings = encodings[:self.max_length + 1]

        if len(encodings) < self.max_length + 1:
            encodings.append(END_ID)

        x = encodings[:-1]
        y = encodings[1:]

        pad_length = self.max_length - len(x)

        x = x + [PAD_ID] * pad_length
        y = y + [PAD_ID] * pad_length

        mask = [1 if token != PAD_ID else 0 for token in x]

        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
            torch.tensor(mask, dtype=torch.bool)
        )

dataset_train = GPT_dataset(litr, tokenizer)
data_loader_tr = DataLoader(
    dataset_train,
    batch_size=16,
    shuffle=True
)

dataset_valid = GPT_dataset(liva, tokenizer)
data_loader_val = DataLoader(
    dataset_valid,
    batch_size=16,
    shuffle=False
)

