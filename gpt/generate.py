"""Top-k / temperature sampling."""
import torch


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=60, temperature=0.8, top_k=40):
    model.eval()
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt).ids
    prompt_len = len(ids)
    stop_ids = {tokenizer.token_to_id(t)
                for t in ("<|end_dialog|>", "<|speaker1|>", "<|speaker2|>")}

    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-model.max_length:]], dtype=torch.long, device=device)
        logits = model(x, torch.ones_like(x, dtype=torch.bool))[0, -1] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[-1]] = float("-inf")
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
        if next_id in stop_ids:
            break
        ids.append(next_id)

    return tokenizer.decode(ids[prompt_len:], skip_special_tokens=False).strip()
