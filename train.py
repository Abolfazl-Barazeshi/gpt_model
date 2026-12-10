"""Train the model, evaluate on the test set and save everything to my_gpt/."""
import torch
import torch.nn as nn
from gpt.tokenizer import PAD_ID
from gpt.model import model
from gpt.data import data_loader_tr, data_loader_val

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_ID
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.01
)

epochs = 10

def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    epochs,
    device
):

    for epoch in range(epochs):

        # ======================
        # Training
        # ======================

        model.train()

        train_loss = 0

        for x, y, mask in train_loader:

            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()

            logits = model(x, mask)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ======================
        # Validation
        # ======================

        model.eval()

        val_loss = 0

        with torch.no_grad():

            for x, y, mask in val_loader:

                x = x.to(device)
                y = y.to(device)
                mask = mask.to(device)

                logits = model(x, mask)

                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                )

                val_loss += loss.item()

        val_loss /= len(val_loader)

        # ======================
        # Results
        # ======================

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f}"
        )

    return model


model = train_model(
    model=model,
    train_loader=data_loader_tr,
    val_loader=data_loader_val,
    optimizer=optimizer,
    criterion=criterion,
    epochs=10,
    device=device
)
