# The alignment model on the graphics card: a measurement

Not part of biolgca, and not meant to be merged. It answers one question: how much faster is a graphics card than the
compiled core for a simple model (alignment, hexagonal lattice, volume exclusion, six velocity channels)?

| File | Content |
| --- | --- |
| `lgca_gpu.js` | the model in WebGPU. `enumerate` weighs all configurations of a node, `channels` fills channel after channel as the compiled core does |
| `alignment.c` | `enumerate` with the same random numbers for the processor, native or as WebAssembly |
| `bench.js` | the measurements in a page |
| `tests/starts.py`, `check_gpu.mjs`, `compare.py` | comparison with biolgca (NumPy): whole runs, and the probabilities of single nodes |
