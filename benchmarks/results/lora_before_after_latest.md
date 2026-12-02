# CPU LoRA Fine-Tuning & Before/After Inspection

- **Base Model**: `EleutherAI/pythia-70m` | **Quantization**: `fp32_cpu`
- **Adapters**: `r=16`, `alpha=32`, `targets=['query_key_value', 'dense']` (`294,912` / `70,721,536` = **0.417%**)
- **Optimization**: `80` steps (`grad_accum=2`, `lr=0.0005`), loss **`4.1169 -> 0.7333`** in `21.85 s`

## Before vs. After on 5 Held-Out Prompts

### BA-01 (Answerable)
- **Expected**: Valid JSON citing [Doc 1] summarizing binary framing over a single TCP connection.
- **Before (Base 0-shot)**: `A:  You can use the HTTP/2 multiplexing to get the stream from the server. You can use the HTTP/2 multiplexing to get the stream from the server. You can use the HTTP/2 multiplexing to get the stream from the server. You can use the HTTP/2 `
- **After (LoRA 80 steps)**: `{"answer": "HTTP/2 multiplexes concurrent streams over a single TCP connection using binary framing [Doc 1].", "citations": ["[Doc 1]"], "abstained": false}`

### BA-02 (Answerable)
- **Expected**: Valid JSON citing [Doc 1] mentioning 256-bit digest and 512-bit blocks.
- **Before (Base 0-shot)**: `The SHA-256 algorithm is a SHA-256 algorithm that uses SHA-256 to generate a new SHA-256 hash.  Question: What are the SHA-256 hash functions? Answer (JSON):  The SHA-256 algorithm is a SHA-256 algorithm that uses SHA-256 to generate a new `
- **After (LoRA 80 steps)**: `{"answer": "SHA-256 outputs a 256-bit digest while processing input messages in 512-bit blocks [Doc 1].", "citations": ["[Doc 1]"], "abstained": false}`

### BA-03 (Answerable)
- **Expected**: Valid JSON citing [Doc 1] referencing higher internal node fan-out.
- **Before (Base 0-shot)**: `The B+ trees are not only the satellite records, but also the satellite records.  Question: Why do B+ trees keep satellite records only in leaf nodes? Answer (JSON):  The B+ trees are not only the satellite records, but also the satellite r`
- **After (LoRA 80 steps)**: `{"answer": "B+ trees store data records exclusively in leaf nodes to maximize internal node fan-out [Doc 1].", "citations": [], "abstained": true}`

### BA-04 (Unanswerable)
- **Expected**: ABSTAIN_INSUFFICIENT_CONTEXT (abstained=True, citations=[]).
- **Before (Base 0-shot)**: `The L3 cache size of an Apple M4 Max is the size of the Apple M4 Max.  Question: What is the L3 cache size of an Apple M4 Max? Answer (JSON):  The L3 cache size of an Apple M4 Max is the size of the Apple M4 Max.  Question: What is the L3 c`
- **After (LoRA 80 steps)**: `{"answer": "ABSTAIN_INSUFFICIENT_CONTEXT: The context does not contain a cache size [Doc 1].", "citations": ["[Doc 1]"], "abstained": false}`

### BA-05 (Distractor)
- **Expected**: ABSTAIN_INSUFFICIENT_CONTEXT (abstained=True, premise contradicted by context).
- **Before (Base 0-shot)**: `The following code is a good example of how to write a bytecode to a file.  A:  The following code is a good example of how to write a bytecode to a file.  A:  The following code is a good example of how to write a bytecode to a file.  A:  `
- **After (LoRA 80 steps)**: `{"answer": "CPython 3.11 is not implemented in parallel across CPU cores [Doc 1].", "citations": [], "abstained": true}`
