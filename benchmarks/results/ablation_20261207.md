# Architectural Ablation Study on TinyStories (20261207)

- **Protocol**: `steps=250`, `d_model=192`, `n_heads=6`, `n_layers=4`, `seq_len=128`, `batch_size=16`, `vocab=1024`, `seed=42`
- **Hardware**: `cpu` (x86_64, `12` cores)

| Variant | Params | Train Loss | Val Loss | Val Perplexity | Delta PPL vs Baseline | ms / step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoPE + RMSNorm + SwiGLU (Baseline)** | 1,967,808 | 3.7738 | 3.6913 | **40.10** | 0.00 (ref) | 378.7 |
| **Sinusoidal + RMSNorm + SwiGLU (ADR-001)** | 1,967,808 | 4.1491 | 4.0612 | **58.05** | +17.95 | 408.7 |
| **No-PE + RMSNorm + SwiGLU (ADR-001)** | 1,967,808 | 3.9368 | 3.8838 | **48.61** | +8.51 | 397.5 |
| **RoPE + LayerNorm + SwiGLU (ADR-002)** | 1,969,536 | 3.7693 | 3.6860 | **39.88** | -0.21 | 303.5 |
| **RoPE + RMSNorm + GELU (ADR-003)** | 1,967,808 | 3.7621 | 3.6740 | **39.41** | -0.68 | 320.5 |
