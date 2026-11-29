# MatrixMul-Optimization

A matrix multiplication optimization project in C, with OpenMP parallelization, a Python benchmark framework, and a performance analysis tied to the cache hierarchy.

Goal: understand **why** some versions are faster than others, not just measure it.

## Contents

- [Implementations](#implementations)
- [Build and usage](#build-and-usage)
- [Benchmark framework](#benchmark-framework)
- [Hardware and measurement environment](#hardware-and-measurement-environment)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations and future work](#limitations-and-future-work)
- [Repository layout](#repository-layout)

## Implementations

Matrices are flat arrays of `double` allocated with `malloc` and filled with `rand() % 10` (`srand(42)`). Because the values are small integers, **all variants must produce exactly the same checksum**: this is the first correctness check.

| Index | Function | Description |
|---|---|---|
| 0 | IJK | Naive version, three nested loops |
| 1 | IKJ | Loop order changed so that access to B and C is sequential along rows |
| 2 | Blocked IIKKJJ-IKJ | Tiling with block loops `ii, kk, jj` |
| 3 | Blocked IIJJKK-IKJ | Tiling with block loops `ii, jj, kk` |

The `-p` flag enables OpenMP. In the parallel tiled variant I use `#pragma omp parallel for collapse(2)` over the `ii` and `jj` loops: each tile of C is written by a single thread, so there are no race conditions.

In the tiling, the inner loop bounds use `min(ii + B, N)` (and the equivalents), so it also works when `B` does not divide `N`.

## Build and usage

```bash
gcc -std=c11 -O2 -Wall -Wextra -fopenmp -o matrixMul matrixMul.c
```

```bash
./matrixMul -n 1024 -f 3 -b 64 --csv
./matrixMul -n 2048 -f 3 -b 256 -p -t 12 -v
```

| Option | Meaning |
|---|---|
| `-n <int>` | Matrix size (N x N) |
| `-f <int>` | Function index (0-3) |
| `-t <int>` | Number of threads (with `-p`) |
| `-b <int>` | Block size (functions 2 and 3) |
| `-p` | Parallel execution (OpenMP) |
| `-v` | Verbose output |
| `--help` | Help |

CSV output: `n,function,parallel,threads,block,time,checksum`. The time is measured with `omp_get_wtime()` around the multiplication only (it excludes allocation, initialization and the checksum).

## Benchmark framework

`bench.py` reads a TOML file describing the experiments, runs them, and writes `results/<name>.csv`.

Requirements: Python 3.11+ (for `tomllib`). For the plots: `pandas` and `matplotlib`.

Example config:

```toml
[defaults]
fIdx = 1
matSize = [1024]
threads = [1]
blockSize = [64]
parallel = 0
reps = 7

[warmup]
seconds = 90
fIdx = 3
matSize = [1024]
blockSize = [64]
parallel = 0
threads = [1]

[[job]]
fIdx = 3
blockSize = [8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024]

[[job]]
fIdx = 1
```

```bash
python3 bench.py configs/blocks.toml
python3 plot.py results/blocks.csv
```

How it works:

- Each `[[job]]` inherits the values from `[defaults]`. Lists (`matSize`, `threads`, `blockSize`) are expanded into all combinations.
- Parameters that do not apply are normalized: a serial job uses 1 thread, and functions 0 and 1 ignore the block size.
- **All runs from all jobs are shuffled** (fixed seed) before being executed, so a slow drift of the machine (temperature, frequency) is spread across all configurations instead of looking like a trend.
- An initial **warm-up** phase (not recorded) brings the CPU to a stable thermal state.
- The CSV is written row by row with a `flush`, so an interrupted sweep keeps the measurements already taken.

## Hardware and measurement environment

| | |
|---|---|
| CPU | AMD Ryzen 9 3900X, 12 cores / 24 threads (SMT enabled), max 4.67 GHz |
| Cache | L1d 32 KiB and L2 512 KiB per core (384 KiB and 6 MiB total over 12 instances), L3 64 MiB in 4 instances (16 MiB per CCX) |
| Environment | Void Linux live image booted from USB |
| Kernel | 6.18.65_1 |
| Compiler | gcc 14.2.1 (20250405), `-O2 -fopenmp` |
| Governor | performance |
| Frequency boost | enabled |
| OpenMP pinning | none |

## Methodology

- Multiple repetitions per point, with shuffled run order.
- Aggregation: median.
- Warm-up: 60 s, 24 threads, parallel, N=4096 before each sweep.
- Every comparison shown in a plot comes from the **same file and the same session**.

## Results

> Values are read from the plots with an uncertainty of about ±0.005 s. Without error bars, **differences below roughly 5% are not interpreted**. Observations are split into three levels: *measured*, *explanation supported by the numbers*, and *unverified hypothesis*.

![Time vs block size, serial](plots/blocks_serial.png)
*Function 3, serial, N = 1024.*

![Time vs block size, parallel](plots/blocks_parallel.png)
*Function 3, parallel, 24 threads, N = 2048.*

### Serial, N = 1024

**Measured**

- B = 8 is the worst point (≈ 0.62 s). At B = 16 the time drops to ≈ 0.45 s and reaches a low zone at B = 32-48 (≈ 0.40 s).
- The absolute minimum is B = 1024 (≈ 0.38 s). With N = 1024, B = 1024 means **a single tile**, i.e. it is identical to IKJ without tiling.
- At this N, no tested block size significantly beats plain IKJ: 32-48 and 512 differ by less than the noise.
- ≈ 5 GFLOPS, a plausible value for scalar code with `-O2`.

**Supported explanation**

- Very small blocks (8, 16) are slow because the inner `j` loop has few iterations: loop overhead dominates and there is little useful work per iteration.

**Unverified hypotheses**

- The low zone at 32-48 may correspond to a B tile that fits in L1 (B²·8 bytes = 8-18 KiB out of 32 KiB), but the gain over no tiling is zero, so it is not a measurable advantage.
- The "bump" between B = 64 and about 448 may come from conflict misses: with N = 1024 the rows are 8 KiB apart (a power of two) and land in the same L1 sets. Alternatives: DTLB pressure, or the prefetcher restarting on every row.
- The fact that the time decreases from B = 96 to B = 512 cannot be explained by cache capacity alone, since larger tiles should be worse.

### Parallel, N = 2048, 24 threads

**Measured**

- B = 8 ≈ 0.75 s and B = 16 ≈ 0.51 s. Low plateau between B = 32 and 256 (≈ 0.33-0.37 s), with the minimum around B = 128-256 (≈ 0.33 s).
- Beyond B ≈ 320 the time rises in a zigzag pattern, up to ≈ 1.27 s at B = 1024.
- ≈ 52 GFLOPS in total, i.e. about 4-5 GFLOPS per core, consistent with the serial result.

**Explanation supported by the numbers**

With `collapse(2)` the number of parallel tasks is ⌈N/B⌉²:

| B | tasks | time (≈ s) |
|---|---|---|
| 256 | 64 | 0.33 |
| 320 | 49 | 0.41 |
| 384 | 36 | 0.39 |
| 448 | 25 | 0.48 |
| 512 | 16 | 0.42 |
| 640 | 16 | 0.56 |
| 768 | 9 | 0.65 |
| 896 | 9 | 0.89 |
| 1024 | 4 | 1.27 |

- **The rise on the right is not a cache effect but an effect of parallelism granularity.** With few tiles and many threads, threads sit idle: at B = 1024 at most 4 of the 24 threads work.
- The zigzag is consistent with load imbalance: with 25 tasks on 24 threads, one thread runs two rounds while the others wait, whereas with 16 tasks a single round is enough. The model overestimates the effect, probably because the edge tiles are smaller.

**Unverified hypotheses**

- Small blocks may also suffer from shared memory traffic or false sharing on C.
- SMT (two threads per core share L1/L2), the split into 4 CCXs, and thread pinning affect scaling, but they have not been isolated.

### Serial vs parallel

N and the thread count differ, so **times are not compared**, only the shapes. The left side (B ≤ 16 penalized) is common to both; the right side is harmless in the serial case and strongly penalizing in the parallel case.

### Summary

**Most solid results**

1. In the parallel case, the degradation for large B depends on the number of tasks ⌈N/B⌉² relative to the number of threads.
2. B ≤ 16 is clearly worse than B = 32 in both the serial and the parallel case.
3. In the serial case at N = 1024, no tested B significantly beats plain IKJ.

**Most uncertain**

1. The bump between B = 64 and 448 in the serial case. Planned test: padding the leading dimension (N + 8) and DTLB/L1 counters with `perf stat`.
2. The exact position of the parallel minimum (128 vs 256). Planned test: at least 30 repetitions with IQR and boxplots.
3. The role of SMT, CCXs and pinning. Planned test: 12 vs 24 threads with `OMP_PLACES=cores OMP_PROC_BIND=close`.

## Limitations and future work

- The current plots lack error bars (min-max or IQR) and the IKJ reference line.
- Tiling should give an advantage once B no longer fits in the caches: this needs to be checked with N = 2048 or 4096 in the serial case, and it is the experiment missing to answer "when does tiling pay off?".
- `schedule(dynamic)` on the `collapse(2)` loop should reduce the zigzag.
- Experiments on the number of threads (speedup and efficiency) and on time versus N (IJK/IKJ ratio).
- Compile with `-O3 -march=native` and check vectorization (`-fopt-info-vec`); compare against a BLAS (OpenBLAS `dgemm`); hardware counters with `perf stat` on native Linux.

## Repository layout

```
MatrixMul-Optimization/
├── matrixMul.c        # implementations and CLI
├── bench.py           # benchmark driver (reads TOML configs)
├── plot.py            # plots from results/*.csv
├── configs/           # experiment definitions (.toml)
├── results/           # CSV measurements
├── plots/             # plot images
└── requirements.txt   # pandas, matplotlib
```
