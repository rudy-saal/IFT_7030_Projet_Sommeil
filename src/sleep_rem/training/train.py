"""Shared PyTorch train/val loop, used by both cnn1d.py and attnsleep/model.py.

TODO (Jalon 3 — Personne B, build against cnn1d.py first since it's simpler, then
verify attnsleep/model.py plugs into the same function without changes):
- train_torch_model(model, train_loader, val_loader, loss_fn, optimizer, scheduler,
  n_epochs, device) -> history: standard training loop. Confirm torch.cuda.is_available()
  and that model/tensors actually end up on cuda:0 (not silently CPU) — see the
  plan's verification section.
"""


"""Shared PyTorch training/validation loop for CNN1D and AttnSleep.

Minimal proof of concept (Milestone 3), initially tested on synthetic data.
"""

import torch


def train_torch_model(
    model,
    train_loader,
    val_loader,
    loss_fn,
    optimizer,
    scheduler=None,
    n_epochs=1,
    device="cpu",
):
    """Train and validate a PyTorch model.

    Args:
        model: Instantiated PyTorch model (nn.Module).
        train_loader: DataLoader containing the training dataset.
        val_loader: DataLoader containing the validation dataset.
        loss_fn: Loss function, e.g. CrossEntropyLoss.
        optimizer: Configured PyTorch optimizer.
        scheduler: Optional learning rate scheduler.
        n_epochs: Number of training epochs.
        device: Target device ("cpu" or "cuda").

    Returns:
        Dictionary containing training/validation loss and accuracy
        for each epoch.
    """

    device = torch.device(device)
    model = model.to(device)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    for epoch in range(n_epochs):

        # ----- Training -----
        model.train()

        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0

        for signals, labels in train_loader:

            signals = signals.to(device)
            labels = labels.to(device)

            # Reset gradients, compute loss, and update model parameters.
            optimizer.zero_grad()

            logits = model(signals)
            loss = loss_fn(logits, labels)

            loss.backward()
            optimizer.step()

            # Accumulate sample-weighted loss and correct predictions.
            batch_size = labels.size(0)

            train_loss_sum += loss.item() * batch_size
            train_correct += (
                (logits.argmax(dim=1) == labels).sum().item()
            )
            train_count += batch_size

        if train_count == 0:
            raise ValueError("Training DataLoader is empty.")

        train_loss = train_loss_sum / train_count
        train_accuracy = train_correct / train_count

        # ----- Validation -----
        model.eval()

        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0

        # Disable gradient computation during validation.
        with torch.no_grad():

            for signals, labels in val_loader:

                signals = signals.to(device)
                labels = labels.to(device)

                logits = model(signals)
                loss = loss_fn(logits, labels)

                batch_size = labels.size(0)

                val_loss_sum += loss.item() * batch_size
                val_correct += (
                    (logits.argmax(dim=1) == labels).sum().item()
                )
                val_count += batch_size

        if val_count == 0:
            raise ValueError("Validation DataLoader is empty.")

        val_loss = val_loss_sum / val_count
        val_accuracy = val_correct / val_count

        # ----- Training history -----
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        # Update the optional learning rate scheduler.
        if scheduler is not None:
            scheduler.step()

        # Display results for the current epoch.
        print(
            f"Epoch {epoch + 1}/{n_epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Train acc: {train_accuracy:.3f} | "
            f"Val acc: {val_accuracy:.3f}"
        )

    return history