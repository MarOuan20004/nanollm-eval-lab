# PyTorch Decoder-Only KV-Cache Benchmark (20261115)

- **Hardware**: `cpu` (x86_64, `12` cores, PyTorch `2.15.0+cu132`)
- **Architecture**: `n_layers=4`, `d_model=256`, `n_heads=8` (RoPE + RMSNorm + SwiGLU)

## 1. Latency, Memory, and Theoretical FLOPs Comparison

| Length L | No-Cache (ms) | With KV-Cache (ms) | Speedup | Peak RAM No-Cache (KB) | Peak RAM KV-Cache (KB) | FLOPs No-Cache (M) | FLOPs KV-Cache (M) | FLOPs Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64** | 374.32 | **279.80** | **1.34x** | 16.5 | 529.2 | 14509.70 | 479.43 | 30.26x |
| **128** | 917.24 | **532.56** | **1.72x** | 16.4 | 1041.2 | 62653.37 | 982.61 | 63.76x |
| **256** | 3266.84 | **990.00** | **3.30x** | 16.4 | 2065.2 | 265727.67 | 2039.32 | 130.30x |
| **512** | 12676.93 | **2599.59** | **4.88x** | 16.5 | 4113.3 | 1159153.75 | 4354.05 | 266.22x |
| **1024** | 88690.70 | **6738.01** | **13.16x** | 16.5 | 8209.3 | 5376152.08 | 9788.82 | 549.21x |

## 2. Latency Scaling Curve

```text
Generation Latency Scaling (ms) : [###] No-Cache vs [===] With KV-Cache
-----------------------------------------------------------------------
L=  64 | No-Cache : #                                           374.3 ms
       | KV-Cache : =                                           279.8 ms (1.34x)
L= 128 | No-Cache : #                                           917.2 ms
       | KV-Cache : =                                           532.6 ms (1.72x)
L= 256 | No-Cache : #                                          3266.8 ms
       | KV-Cache : =                                           990.0 ms (3.30x)
L= 512 | No-Cache : ######                                    12676.9 ms
       | KV-Cache : =                                          2599.6 ms (4.88x)
L=1024 | No-Cache : ########################################  88690.7 ms
       | KV-Cache : ===                                        6738.0 ms (13.16x)
```
