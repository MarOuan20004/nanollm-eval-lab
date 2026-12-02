# PyTorch Decoder-Only KV-Cache Benchmark (20261207)

- **Hardware**: `cpu` (x86_64, `12` cores, PyTorch `2.15.0+cu132`)
- **Architecture**: `n_layers=4`, `d_model=256`, `n_heads=8` (RoPE + RMSNorm + SwiGLU)

## 1. Latency, KV-Cache Tensor Footprint, Throughput, and FLOPs Comparison

| Length L | No-Cache (ms) | With KV-Cache (ms) | Speedup | KV-Cache Footprint (KB) | FLOPs No-Cache (M) | FLOPs KV-Cache (M) | FLOPs Ratio | No-Cache (GFLOP/s) | KV-Cache (GFLOP/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64** | 117.78 | **56.34** | **2.09x** | 512.0 | 14509.70 | 479.43 | 30.26x | 123.19 | 8.51 |
| **128** | 439.19 | **124.34** | **3.53x** | 1024.0 | 62653.37 | 982.61 | 63.76x | 142.66 | 7.90 |
| **256** | 1786.95 | **588.87** | **3.03x** | 2048.0 | 265727.67 | 2039.32 | 130.30x | 148.70 | 3.46 |
| **512** | 9709.20 | **699.50** | **13.88x** | 4096.0 | 1159153.75 | 4354.05 | 266.22x | 119.39 | 6.22 |
| **1024** | 66226.55 | **3360.72** | **19.71x** | 8192.0 | 5376152.08 | 9788.82 | 549.21x | 81.18 | 2.91 |

## 2. Roofline Model Note: Why Theoretical FLOPs Ratio Exceeds Empirical Speedup

Theoretical FLOPs reduction reaches up to 549.2x at L=1024 while empirical wall-clock speedup is 19.71x:
- **No-Cache (`SGEMM`, compute-bound):** Recomputing the full `seq_len = t` context executes dense matrix-matrix multiplications with high arithmetic intensity, sustaining high GFLOP/s in BLAS/oneDNN.
- **KV-Cache (`GEMV`, memory-bandwidth & dispatch bound):** Incremental decoding processes `seq_len = 1` per step, turning linear layers into memory-bandwidth-bound matrix-vector products with lower GFLOP/s, plus per-token Python/ATen kernel dispatch and `torch.cat` cache reallocation overhead.
- **Net Latency Win:** Even with lower hardware utilization (GFLOP/s), eliminating redundant quadratic recomputation shifts per-step scaling from O(T^2) toward O(T) and total generation from O(T^3) toward O(T^2).

## 3. Latency Scaling Curve

```text
Generation Latency Scaling (ms) : [###] No-Cache vs [===] With KV-Cache
-----------------------------------------------------------------------
L=  64 | No-Cache : #                                           117.8 ms
       | KV-Cache : =                                            56.3 ms (2.09x)
L= 128 | No-Cache : #                                           439.2 ms
       | KV-Cache : =                                           124.3 ms (3.53x)
L= 256 | No-Cache : #                                          1787.0 ms
       | KV-Cache : =                                           588.9 ms (3.03x)
L= 512 | No-Cache : ######                                     9709.2 ms
       | KV-Cache : =                                           699.5 ms (13.88x)
L=1024 | No-Cache : ########################################  66226.6 ms
       | KV-Cache : ==                                         3360.7 ms (19.71x)
```
