"""TCE (Temporal Context Encoder): causal conv + multi-head self-attention, no LSTM.

TODO (Jalon 3 — Personne C):
- class TCE(nn.Module): 2 stacked blocks of (causal Conv1d -> multi-head self-attention),
  num_heads=5, d_model=80 (already calibrated for Sleep-EDF in the AttnSleep paper,
  no recalculation needed). Operates on AFR's output sequence.
"""
