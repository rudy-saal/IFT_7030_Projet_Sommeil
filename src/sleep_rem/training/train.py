"""Shared PyTorch train/val loop, used by both cnn1d.py and attnsleep/model.py.

TODO (Jalon 3 — Personne B, build against cnn1d.py first since it's simpler, then
verify attnsleep/model.py plugs into the same function without changes):
- train_torch_model(model, train_loader, val_loader, loss_fn, optimizer, scheduler,
  n_epochs, device) -> history: standard training loop. Confirm torch.cuda.is_available()
  and that model/tensors actually end up on cuda:0 (not silently CPU) — see the
  plan's verification section.
"""
