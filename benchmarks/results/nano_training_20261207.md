# NanoDecoderLM Training Report (20261207)

- **Dataset**: `tinystories` (1,041,028 train tokens / 99,313 held-out val tokens)
- **Architecture**: `n_layers=4`, `d_model=192`, `n_heads=6`, `vocab_size=1024`, `rope + rmsnorm + swiglu` (**1,967,808 params**)
- **Hardware**: `cpu` (x86_64, `12` cores) | **Elapsed**: `193.17 s` (`6311.5 tok/s`)
- **Result**: Val loss `6.9743 -> 2.8723` | Val perplexity **`1068.81 -> 17.68`**

## 1. Training & Held-Out Validation Curve

| Step | Train Loss | Val Loss | Val Perplexity |
| :---: | :---: | :---: | :---: |
| 0 | — | 6.9743 | 1068.81 |
| 100 | 4.7001 | 4.3613 | 78.36 |
| 200 | 3.6791 | 3.5756 | 35.71 |
| 300 | 3.3650 | 3.2631 | 26.13 |
| 400 | 3.1717 | 3.0491 | 21.10 |
| 500 | 2.9732 | 2.9350 | 18.82 |
| 600 | 3.0211 | 2.8723 | 17.68 |

## 2. Sample Generations (`use_kv_cache=True`, `temperature=0.8`, `top_k=30`)

**Sample 1** (prompt: `Once upon a time, a little`):
> Once upon a time, a little girl named Lily. She was a big, but Sarah loved to play with her room and Lily were playing with her toys in the park when she saw a big tree. Her mom heard arms and wanted to eat it. But she

**Sample 2** (prompt: `One day, Lily found a`):
> One day, Lily found a big spiftle. She saw a big pench on the tub. She asked her. She was very brave and she smiled. Lily said, "I think can't want to play with them. I need

**Sample 3** (prompt: `The small dog wanted to`):
> The small dog wanted to get the way. "But I have to explore the bag and help me."

And playing, the mother tried to go to the room and a gather again. They laughed and saw a big tree! It

**Sample 4** (prompt: `Tom and his mom went to`):
> Tom and his mom went to the park. But the little girl was a bigger and he decided to go home.

The davy man asked Lily what was done, but the duck was so happy. She ran to the park and started
