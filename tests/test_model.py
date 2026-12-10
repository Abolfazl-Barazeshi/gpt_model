import torch

from gpt.model import GPT


def make():
    torch.manual_seed(0)
    return GPT(vocab_size=50, dim=32, num_heads=4, num_layers=2, max_length=16).eval()


def test_output_shape():
    x = torch.randint(0, 50, (2, 8))
    assert make()(x, torch.ones_like(x, dtype=torch.bool)).shape == (2, 8, 50)


def test_no_future_leak():
    model = make()
    x = torch.randint(0, 50, (1, 8))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 1) % 50
    mask = torch.ones_like(x, dtype=torch.bool)
    assert torch.allclose(model(x, mask)[:, :-1], model(y, mask)[:, :-1])
