"""Train the model, evaluate on the test set and save everything to my_gpt/."""
import json
import math
import os
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gpt import config as C
from gpt.data import encode, load_dialogs, make_collate, train_tokenizer
from gpt.model import GPT


def loss_and_count(model, batch, pad_id, device):
    x, y, mask = (t.to(device) for t in batch)
    logits = model(x, mask)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                           ignore_index=pad_id, reduction="sum")
    return loss, (y != pad_id).sum()


@torch.no_grad()
def evaluate(model, loader, pad_id, device):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        loss, n = loss_and_count(model, batch, pad_id, device)
        total += loss.item()
        count += n.item()
    return total / count


def main():
    random.seed(C.SEED)
    torch.manual_seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)

    data = load_dialogs()
    tokenizer = train_tokenizer(data["train"], C.VOCAB_SIZE)
    tokenizer.save(f"{C.OUTPUT_DIR}/tokenizer.json")
    pad_id = tokenizer.token_to_id("<pad>")

    loaders = {
        split: DataLoader(encode(texts, tokenizer, C.MAX_LENGTH),
                          batch_size=C.BATCH_SIZE, shuffle=split == "train",
                          collate_fn=make_collate(pad_id))
        for split, texts in data.items()
    }

    model_args = dict(vocab_size=tokenizer.get_vocab_size(), dim=C.DIM,
                      num_heads=C.NUM_HEADS, num_layers=C.NUM_LAYERS,
                      max_length=C.MAX_LENGTH, dropout=C.DROPOUT)
    with open(f"{C.OUTPUT_DIR}/config.json", "w") as f:
        json.dump(model_args, f, indent=2)
    model = GPT(**model_args).to(device)
    print(f"Device: {device} | Parameters: "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": C.WEIGHT_DECAY},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=C.LR, betas=(0.9, 0.95))

    total_steps = C.EPOCHS * len(loaders["train"])
    warmup = int(0.05 * total_steps)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_path = f"{C.OUTPUT_DIR}/model.pth"
    best_val, bad_epochs = float("inf"), 0

    for epoch in range(C.EPOCHS):
        model.train()
        total, count = 0.0, 0
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss, n = loss_and_count(model, batch, pad_id, device)
            (loss / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
            count += n.item()

        val = evaluate(model, loaders["validation"], pad_id, device)
        print(f"Epoch {epoch + 1}/{C.EPOCHS} | train {total / count:.4f} "
              f"| val {val:.4f} (ppl {math.exp(val):.1f})")

        if val < best_val:
            best_val, bad_epochs = val, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= C.PATIENCE:
                print("Early stopping.")
                break

    model.load_state_dict(torch.load(best_path, map_location=device))
    test = evaluate(model, loaders["test"], pad_id, device)
    print(f"Test loss {test:.4f} | perplexity {math.exp(test):.1f}")


if __name__ == "__main__":
    main()
