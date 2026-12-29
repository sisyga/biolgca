# The alignment model on the graphics card: a measurement

Not part of biolgca, and not meant to be merged. It answers one question: how much faster is a graphics card than the
compiled core for a simple model (alignment, hexagonal lattice, volume exclusion, six velocity channels)?

| File | Content |
| --- | --- |
| `lgca_gpu.js` | the model in WebGPU. `enumerate` weighs all configurations of a node, `channels` fills channel after channel as the compiled core does |
| `alignment.c` | `enumerate` with the same random numbers for the processor, native or as WebAssembly |
| `bench.js` | the measurements in a page |
| `tests/starts.py`, `check_gpu.mjs`, `compare.py` | comparison with biolgca (NumPy): whole runs, and the probabilities of single nodes |
| `core_native.py` | the compiled core and NumPy on a machine itself |

## Results, 2026-12-29

Windows PC with a Radeon RX 6700 XT and a Ryzen 7 5800X (8 cores, 16 threads); graphics card and WebAssembly in the
browser of the Claude app (Chromium 156). Milliseconds per step, half of all channels filled (3 cells per node),
reflecting walls, beta = 3. With 0.5 cells per node the card needs 0 to 30 % less, the compiled core up to 30 % less.

| Nodes | 52² | 200² | 500² | 1000² | 2000² |
| --- | --- | --- | --- | --- | --- |
| NumPy | 2.3 | 31 | | 765 | |
| Compiled core, browser (1 thread) | 0.4 | 5.4 | 34 | 145 | |
| Compiled core, desktop (1 thread) | 0.24 | 3.2 | 22 | 91 | 378 |
| `alignment.c`, desktop, 1 thread | 0.15 | 2.0 | 12 | 50 | 200 |
| `alignment.c`, desktop, 16 threads | 0.05 | 0.40 | 2.2 | 7.3 | 23 |
| Graphics card, many steps at once (`channels` to `enumerate`) | 0.03 | 0.02-0.03 | 0.06-0.09 | 0.21-0.31 | 0.84-1.3 |
| ... and a picture drawn on the card after every step | 0.12-0.14 | 0.12-0.13 | 0.11-0.12 | 0.25-0.34 | 0.90-1.3 |
| ... and the state back in the page after every step | 3.2 | 3.0-3.2 | 3.1-3.2 | 2.9-3.4 | 5.7-7.3 |

The times of the native processor are means of two runs. Another program used up to half of the processor during them, so
the values for 16 threads are upper limits. The browser core with its picture (`shown` in `bench.js`: measurements and
arrays of a frame, without drawing) needs 270 ms for 1000² nodes instead of 145 ms.

The card gives the same statistics as biolgca in NumPy: 240 runs of 100 steps for four set-ups and seven measures each
(112 tests, smallest p-value 0.017), and the frequencies of single-node configurations agree with exp(beta J . J(s)) / Z
in double precision (chi-squared tests). These ran on an emulated card. On the real one `enumerate` gave exactly the cells
of `alignment.c` in 12 runs of 100 steps on 400² nodes, and `channels` the same mean alignment and density variance.

Pitfall: two calls of `pcg4d` whose inputs differ only in the highest bit give related numbers. The first version of
`channels` did this, and the comparison found it.

Not covered: other graphics cards (integrated ones have far less memory bandwidth), Safari and Firefox, more channels,
several rules in a row, birth and death, fields, cells with identities.
