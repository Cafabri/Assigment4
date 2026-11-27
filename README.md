# Assignment 4 — Distributed Matrix Multiplication with Dask

**BIG DATA · Academic year 2026-2027**  
Grado en Ciencia e Ingeniería de Datos — Universidad de Las Palmas de Gran Canaria  
**Author:** Carlos Falcón Brito  
**Report:** [`report/Assignment04_FalconBrito_Report.pdf`](report/Assignment04_FalconBrito_Report.pdf)

## Research question

How does a block-partitioned matrix multiplication on a Dask cluster scale with the
number of workers, and how much of its time goes to computation, data movement and
framework overhead compared with the sequential and OpenMP versions of Assignment 3?

The predictions were committed before the full experiment: [`report/hypotheses.md`](report/hypotheses.md).

## How the distributed version works

`mmdist/dask_matmul.py`

1. **Partitioning** – A and B (n × n, float64) are cut into a q × q grid of square blocks
   (q = 4 by default, so 16 blocks each).
2. **Distribution** – the client scatters the 2q² input blocks round-robin over the workers.
3. **Computation** – one Dask task per output block: `C[i][j] = Σ_k A[i][k] · B[k][j]`.
   The scheduler places each task on a worker; missing blocks are copied from other
   workers. Each task runs the *same* sequential cache-blocked C kernel used as the
   baseline (Assignment 3), loaded with `ctypes`.
4. **Collection** – the client gathers the q² result blocks and assembles C.

Because every task adds its k blocks in increasing order, the result is
**bit-identical** to the sequential kernel (checked in `tests/test_correctness.py`).

## Reused material

From [Cafabri/Assigment3](https://github.com/Cafabri/Assigment3), commit `e68cef9`:
`c/matmul.c`, `c/matmul.h`, `c/parallel.c`, `c/parallel.h` (copied unchanged), the
SplitMix64 input generator with seeds 42/43 (re-implemented in NumPy in
`mmdist/inputs.py`), the block size b = 32, the compiler flags of the `scalar` build and
the checksums (`results/assignment3_checksums.csv`). The checksums of our products are
equal to those of Assignment 3, so the inputs are the same matrices.

## Repository structure

```
├── run_experiment.py        # builds the kernels, records the environment, runs everything
├── c/                       # C kernels of Assignment 3 + kernel_api.c (small helpers)
├── mmdist/
│   ├── kernels.py           # builds/loads c/kernels.dll (ctypes)
│   ├── inputs.py            # SplitMix64 input matrices (same as Assignments 1-3)
│   └── dask_matmul.py       # the distributed algorithm
├── bench/
│   ├── bench_local.py       # times the sequential / OpenMP kernel (one process per config)
│   └── bench_dask.py        # starts a LocalCluster and times the Dask version
├── tests/test_correctness.py
├── analysis/analyze.py      # summaries, figures and LaTeX tables
├── results/
│   ├── raw_json/            # raw output of every configuration
│   ├── raw_times.csv        # every run (warm-up and measured), one row per run
│   ├── raw_dask_phases.csv  # client phases, bytes moved between workers, per run
│   ├── raw_dask_tasks.csv   # every task: worker, compute and transfer time
│   ├── memory.csv           # peak working set of every process
│   ├── dask_startup.csv     # cluster start-up time
│   ├── run_status.csv       # OK / TIMEOUT / MEMORY_LIMIT / ERROR per configuration
│   ├── correctness.csv      # 72 correctness checks
│   ├── summary.csv, dask_summary.csv, memory_summary.csv, report_numbers.txt
│   ├── fig_*.png, tables/*.tex
│   └── environment.txt      # hardware, OS, versions, flags, protocol
└── report/                  # hypotheses.md, LaTeX source and PDF
```

## Environment

| Item | Value |
|------|-------|
| Machine | **1 physical machine** (all workers, scheduler and client are local processes) |
| OS | Windows 11 Pro |
| CPU | Intel Core i7-13700KF — 16 cores / 24 logical (8 P-cores with SMT + 8 E-cores) |
| RAM | 31.8 GiB |
| C compiler | gcc 16.1.0 (MSYS2 MinGW64), `-O2 -ffp-contract=off -fopenmp -shared` |
| Python | CPython 3.11.9 |
| Libraries | dask / distributed 2026.11.0, numpy 2.2.0, psutil 6.1.0, pandas 2.2.3, matplotlib 3.10.3 |
| Dask cluster | `LocalCluster(processes=True, threads_per_worker=1, memory_limit=0)`, TCP on 127.0.0.1 |
| Threads | `OMP_NUM_THREADS=1`, `OMP_DYNAMIC=false` for every process; OpenMP uses `num_threads(p)` |

## Reproducing the study

Requirements: Windows, MSYS2 with `mingw-w64-x86_64-gcc` (path set in `mmdist/kernels.py`,
or with the `GCC` environment variable), Python 3.11 and

```bash
pip install "dask[distributed]==2026.11.0" numpy==2.2.0 psutil==6.1.0 pandas==2.2.3 matplotlib==3.10.3
```

Then, from the repository root (close other programs while it runs):

```bash
python tests/test_correctness.py     # builds c/kernels.dll if needed; 72 checks -> results/correctness.csv
python run_experiment.py             # full study (about 46 minutes on this machine)
python analysis/analyze.py           # summaries, figures, tables, report_numbers.txt
```

`python run_experiment.py --smoke` runs tiny sizes into `results/smoke/` to test the
pipeline. A configuration that already has a file in `results/raw_json/` is skipped, so
a stopped run can be resumed. Single configurations can be run by hand:

```bash
python bench/bench_local.py blocked 2000 1 2 5        # method n threads warmups reps
python bench/bench_local.py blocked_omp 2000 8 2 5
python bench/bench_dask.py 2000 8 4 2 5               # n workers q warmups reps
```

To build the report: `cd report && pdflatex -jobname=Assignment04_FalconBrito_Report Assignment4_Report.tex` (twice).

## Data format

`raw_times.csv`: `experiment, method, n, p, q, phase (warmup|measured), rep, time_s, checksum`.
For `blocked`/`blocked_omp`, `time_s` is the kernel only (inputs created and C zeroed
outside the timer); for `dask` it is end-to-end (from A and B in client memory to C
assembled in client memory, cluster start-up excluded). `p` is threads or workers.
All times are in seconds, memory in bytes (peak working set, `psutil`).

## Use of AI

Claude (Anthropic) was used to help plan the experiment, write and debug the scripts
and revise the English of the report. All measurements come from the scripts in this
repository; I checked the code, the results and the references.
