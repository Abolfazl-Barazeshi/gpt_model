"""Chat with a trained model: python chat.py"""
import json

import torch
from tokenizers import Tokenizer

from gpt.config import OUTPUT_DIR
from gpt.generate import generate
from gpt.model import GPT


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(f"{OUTPUT_DIR}/tokenizer.json")
    with open(f"{OUTPUT_DIR}/config.json") as f:
        model = GPT(**json.load(f)).to(device)
    model.load_state_dict(torch.load(f"{OUTPUT_DIR}/model.pth", map_location=device))

    print("Type a message in English (empty line to quit).")
    while text := input("You: ").strip():
        prompt = f"<|speaker1|> {text}\n<|speaker2|>"
        print("Bot:", generate(model, tokenizer, prompt))


if __name__ == "__main__":
    main()
