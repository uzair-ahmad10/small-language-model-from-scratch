import torch.nn as nn
import torch.optim as optim
from sft.model import model
from sft.data import train_loader, val_loader
from sft.model import device
import torch

learning_rate = 2e-5
epochs = 3
gradient_accumulation_steps = 4

optimizer = optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    betas=(0.9, 0.95),
    weight_decay=0.01
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=epochs * len(train_loader)
)

criterion = nn.CrossEntropyLoss(ignore_index=-1)

@torch.no_grad()
def evaluate(model, loader):

    model.eval()

    total_loss = 0
    total_batches = 0

    for X, Y in loader:

        X = X.to(device)
        Y = Y.to(device)

        logits, loss = model(X, Y)

        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / total_batches

    model.train()

    return avg_loss


from tqdm.auto import tqdm
import os

best_val_loss = float("inf")

train_losses = []
val_losses = []

optimizer.zero_grad(set_to_none=True)

for epoch in range(epochs):

    model.train()

    running_loss = 0

    progress_bar = tqdm(
        enumerate(train_loader),
        total=len(train_loader),
        desc=f"Epoch {epoch+1}/{epochs}"
    )

    optimizer.zero_grad(set_to_none=True)

    for step, (X, Y) in progress_bar:

        X = X.to(device)
        Y = Y.to(device)

        # Forward pass
        logits, loss = model(X, Y)

        # Gradient accumulation
        scaled_loss = loss / gradient_accumulation_steps

        # Backpropagation
        scaled_loss.backward()

        running_loss += loss.item()

        # Update parameters
        if (
            (step + 1) % gradient_accumulation_steps == 0
            or (step + 1) == len(train_loader)
        ):

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        progress_bar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
        })

    # Average training loss
    avg_train_loss = running_loss / len(train_loader)

    # Validation loss
    avg_val_loss = evaluate(model, val_loader)

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)

    print(f"\nEpoch: {epoch+1}")
    print(f"Training Loss: {avg_train_loss:.4f}")
    print(f"Validation Loss: {avg_val_loss:.4f}")

    # Save best model
    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        torch.save(
            model.state_dict(),
            "best_sft_model.pt"
        )

        print("Best SFT model saved!")

    # Save latest model
    torch.save(
        model.state_dict(),
        "last_sft_model.pt"
    )

print("\nInstruction Fine-Tuning Completed!")