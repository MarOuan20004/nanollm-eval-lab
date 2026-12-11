# NanoDecoderLM Training Report (20261207)

- **Dataset**: `tinystories` (1,041,028 train tokens / 99,313 held-out val tokens)
- **Architecture**: `n_layers=4`, `d_model=192`, `n_heads=6`, `vocab_size=1024`, `rope + rmsnorm + swiglu` (**1,967,808 params**)
- **Training Hyperparameters**: `steps=600`, `batch_size=16`, `seq_len=128`, `lr=1e-3`, `seed=42`
- **Artifacts**: `artifacts/nano_tinystories/checkpoint.pt` (7.6 MB, gitignored — regenerate via `make train`) & `artifacts/nano_tinystories/tokenizer.json`
- **Hardware**: `cpu` (x86_64, `12` cores, `PyTorch 2.15.0+cu132`) | **Elapsed**: `193.17 s` (`6311.5 tok/s`)
- **Result**: Val loss `6.9743 -> 2.8723` (final train loss `3.0211`) | Val perplexity **`1068.81 -> 17.68`**

## 1. Training & Held-Out Validation Curve

![NanoDecoderLM Loss and Perplexity Curve](../../assets/nano_training_curve.svg)

| Step | Train Loss | Val Loss | Val Perplexity |
| :---: | :---: | :---: | :---: |
| 0 | — | 6.9743 | 1068.81 |
| 100 | 4.7001 | 4.3613 | 78.36 |
| 200 | 3.6791 | 3.5756 | 35.71 |
| 300 | 3.3650 | 3.2631 | 26.13 |
| 400 | 3.1717 | 3.0491 | 21.10 |
| 500 | 2.9732 | 2.9350 | 18.82 |
| 600 | 3.0211 | 2.8723 | 17.68 |

```text
Held-Out Validation Loss Trajectory (6.9743 -> 2.8723 across 600 steps)
Step   0 | ######################################## | 6.9743 (PPL 1068.81)
Step 100 | #########################                | 4.3613 (PPL   78.36)
Step 200 | #####################                    | 3.5756 (PPL   35.71)
Step 300 | ###################                      | 3.2631 (PPL   26.13)
Step 400 | #################                        | 3.0491 (PPL   21.10)
Step 500 | #################                        | 2.9350 (PPL   18.82)
Step 600 | ################                         | 2.8723 (PPL   17.68)
```

## 2. Training-Time Sample Generations (`use_kv_cache=True`, `temperature=0.8`, `top_k=30`)

**Sample 1** (prompt: `Once upon a time, a little`):
> Once upon a time, a little girl named Lily. She was a big, but Sarah loved to play with her room and Lily were playing with her toys in the park when she saw a big tree. Her mom heard arms and wanted to eat it. But she

**Sample 2** (prompt: `One day, Lily found a`):
> One day, Lily found a big spiftle. She saw a big pench on the tub. She asked her. She was very brave and she smiled. Lily said, "I think can't want to play with them. I need

**Sample 3** (prompt: `The small dog wanted to`):
> The small dog wanted to get the way. "But I have to explore the bag and help me."
>
> And playing, the mother tried to go to the room and a gather again. They laughed and saw a big tree! It

**Sample 4** (prompt: `Tom and his mom went to`):
> Tom and his mom went to the park. But the little girl was a bigger and he decided to go home.
>
> The davy man asked Lily what was done, but the duck was so happy. She ran to the park and started

## 3. Verbatim CLI Generation Demo (`make generate`)

Executed against the saved checkpoint (`artifacts/nano_tinystories/checkpoint.pt`, `kv_cache=True`, `temperature=0.8`, `top_k=30`, `seed=42`):

```text
$ make generate
.venv/bin/python3 scripts/generate.py --prompt "Once upon a time, a little" --max-new-tokens 80
Prompt   : Once upon a time, a little
Generated: Once upon a time, a little rabbit came to a big tree. She was very excited. Her mom was very excited and decided to play with her mom.

Lily was scared and said, "The little girl was a big tree so marry. This is sad that it was too fast. Itâ€™s have to be a great jog. In the fillow press, but
Stats    : 80 new tokens in 450.4 ms (177.6 tok/s, kv_cache=True)

$ make generate PROMPT="One day, Lily found a"
.venv/bin/python3 scripts/generate.py --prompt "One day, Lily found a" --max-new-tokens 80
Prompt   : One day, Lily found a
Generated: One day, Lily found a big house with a big, but the light was very tight. She was very excited that she was like a little tree with her friends. She couldn't play with her own toy.

The little girl was a very happy boy for him. She saw a big, little bird, in a big silly, and the little girl said, "Hi, mom. But I
Stats    : 80 new tokens in 210.0 ms (381.0 tok/s, kv_cache=True)
```
