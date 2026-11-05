"""AttnSleep(nn.Module): MRCNN -> AFR -> TCE -> global pool -> Linear(d_model, 2).

TODO (Jalon 3 — Personne C, integrate once training/train.py stabilizes on cnn1d.py):
- class AttnSleep(nn.Module): constructor takes `in_channels` (1/2/3 depending on
  channel config), assembles mrcnn.MRCNN -> afr.AFRBlock -> tce.TCE -> pooling -> FC.
  Output layer: 2 classes (not the original paper's 5).
Reference training hyperparameters (see doc/ARCHITECTURE.md section 5):
batch 128, Adam lr 1e-3 -> 1e-4 after 10 epochs, weight decay 1e-3, ~100 epochs.
"""
