# Predictions (written before the full experiment was run)

Committed before `python run_experiment.py` so that they can be checked against the
results afterwards.

- **H1 (overhead dominates small inputs).** For n = 1000 the Dask version will be slower
  than the sequential kernel even with several workers, because scattering, scheduling
  and gathering take tens of milliseconds while the whole multiplication takes ~0.2 s.
- **H2 (scaling improves with size).** For n = 4000 and 6000 the Dask speedup over the
  sequential kernel will grow with the number of workers up to 8, but its efficiency
  will stay below the OpenMP version with the same number of threads, because Dask has
  to copy the blocks between processes and OpenMP shares one copy of the matrices.
- **H3 (16 workers).** Going from 8 to 16 workers will help little: with a 4 x 4 grid
  there are only 16 tasks, and the extra workers share P-cores (SMT) or run on the
  slower E-cores.
- **H4 (memory).** Total memory of the Dask run will be several times the 24n² bytes of
  the three matrices, because every worker process carries its own Python runtime
  (~70 MB) and blocks are copied to the workers that need them.
- **H5 (granularity).** With 8 workers and n = 4000, a 2 x 2 grid (4 tasks) will leave
  half the workers idle, and a 16 x 16 grid will move much more data (the bytes needed
  by the tasks grow linearly with q), so q = 4 or 8 should be fastest.
