# biolgca on the graphics card: what runs and how fast

State of 2026-12-30. Use: `model.use_backend("gpu")` or `build_model(spec, backend="gpu")`, with
`pip install "biolgca[fast,gpu]"`.

Milliseconds per step on lattices of about a million nodes (the start of each example is repeated to fill the lattice),
on SimonsPC (Radeon RX 6700 XT, Ryzen 7 5800X), in the browser of the Claude app. "CPU" is the compiled core of the
public Studio page, which uses one processor core; for the desktop see "From a Python script".

| Example | GPU | CPU (browser) | Factor |
|---|---|---|---|
| start:flocking | 0.25 | 125 | 500 |
| start:spirals | 0.43 | out of memory |  |
| start:go_or_grow | 0.35 | 207 | 590 |
| start:aggregation | 0.30 | 161 | 540 |
| start:wound_healing | 0.17 | 79 | 460 |
| start:cell_sorting | 0.46 | 329 | 720 |
| start:chemotaxis | 0.14 | 113 | 810 |
| start:diffusion | 0.09 | 13 | 140 |
| start:epidemic | 0.43 | 345 | 800 |
| start:predator_prey | 0.26 | 185 | 710 |
| start:slime_mould | 0.78 | 163 | 210 |
| start:traffic_jam | 0.18 | 128 | 710 |
| start:quorum_sensing | 1.5 | 249 | 170 |
| start:spheroid | 4.6 | 377 | 82 |
| start:tumour_3d | 0.38 | 166 | 440 |
| example:random_walk | 0.08 | 12 | 150 |
| example:alignment | 0.22 | 118 | 540 |
| example:aggregation | 0.19 | 109 | 570 |
| example:nematic_interaction | 0.25 | 143 | 570 |
| example:chemotaxis | 0.14 | 44 | 310 |
| example:persistent_movement | 0.08 | 16 | 200 |
| example:contact_guidance | 0.11 | 34 | 310 |
| example:go_and_grow | 0.22 | 88 | 400 |
| example:go_or_grow | 0.20 | 135 | 680 |
| example:excitable_medium | 0.30 | 228 | 760 |
| example:custom_rest_or_align | 0.21 | 70 | 330 |
| example:multispecies_birth_death | 0.16 | 96 | 600 |
| zoo:allee_effect | 0.21 | 173 | 820 |
| zoo:excitable_media | 0.45 | 477 | 1060 |
| zoo:jamming | 0.81 | 204 | 250 |

## From a Python script

The same computer without a browser: Python 3.13 on Windows 11, `wgpu` 0.33 with Vulkan, and the compiled core with up to
8 threads. Milliseconds per step of `model.advance`. Direct3D 12 takes the same time within about 20 %.

| Example | Lattice | GPU | Compiled core | Factor |
|---|---|---|---|---|
| start:flocking | 100² | 0.12 | 0.58 | 5 |
| start:flocking | 300² | 0.35 | 2.4 | 7 |
| start:flocking | 1000² | 4.3 | 27 | 6 |
| start:flocking | 4000² | 56 | 425 | 8 |
| start:slime_mould | 100² | 0.28 | 0.92 | 3 |
| start:slime_mould | 300² | 0.64 | 5.0 | 8 |
| start:slime_mould | 1000² | 3.9 | 50 | 13 |
| start:evolution (individual cells) | 100² | 0.92 | 3.0 | 3 |
| start:evolution (individual cells) | 1000² | 17 | 50 | 3 |
| start:tumour_3d | 26³ | 0.15 | 0.68 | 5 |
| start:tumour_3d | 100³ | 4.4 | 47 | 11 |
| start:tumour_3d | 200³ | 38 | 480 | 13 |

All 41 examples run with `backend="gpu"`, 38 of them on the card. Shaders of a new model take at most 0.5 s with Vulkan
and 1 s with Direct3D 12, once per process.

## Models with individual cells

The same computer and page, about 500,000 nodes. Both columns are measured on the same grown population: the card makes
the steps until then, then both make a few.

| Example | Cells | GPU | CPU (browser) | Factor |
|---|---|---|---|---|
| start:evolution | 2,270,000 | 2.2 | 180 | 80 |
| example:identity_go_and_grow | 1,060,000 | 1.9 | 93 | 49 |
| example:evolutionary_go_and_grow | 1,310,000 | 1.8 | 108 | 61 |
| example:evolutionary_go_or_grow | 1,780,000 | 3.4 | 229 | 68 |
| example:identity_tumor_growth | 190,000 | 1.2 | 17 | 13 |
| zoo:evolving_front | 2,420,000 | 2.8 | 210 | 76 |
| zoo:phenotypic_plasticity | 980,000 | 2.5 | 107 | 43 |
| zoo:clonal_go_or_grow | 1,020,000 | 2.6 | 130 | 49 |
| zoo:evolution_modes | 6,420,000 | 12 | 492 | 41 |
| zoo:mutational_meltdown | 2,080,000 | 3.2 | 217 | 68 |

The time grows with the number of cells: start:evolution with 6.6 million cells on a million nodes takes 9 ms per step.

40 of 41 examples run on the card. The other one, example:tumour_spheroid, has a rule that only NumPy can run (it needs a number
from the whole lattice). The original lattices of example:evolutionary_go_or_grow and zoo:mutational_meltdown are also too
small for the card.

## Nonlinear reactions

A field whose equation has to be solved by trying, in the web page on a Radeon RX 6700 XT, in milliseconds per step. The compiled
core has one thread there.

| model | lattice | GPU | compiled core |
|---|---|---|---|
| logistic growth and diffusion, implicit | 1000 × 1000 | 10 | 205 |
| glioblastoma with oxygen from vessels that close, steady, 52,000 cells | 200 × 200 | 15 | 22 |
| the same with 22,000 to 25,000 cells | 1000 × 1000 | 141 | 420 |

The steady field takes longest: with one vessel per 16 nodes, 168 iterations per step for the oxygen and its error bound.

## What goes to the compiled core in models of your own

`model.backend.refusal` gives the reason. The model then runs as a whole on the CPU.

- individual cells with volume exclusion on more than 24 channels (3D Moore), rules that read the labels of cells, and more
  than four rules with divisions, one after the other, in a step
- fields with `solver="explicit"`; steady fields with a reaction that may have several solutions, such as a switch; equations
  that need more than 3000 iterations per step
- rules that already run in NumPy with the compiled core
- more than 65,536 cells in a channel, more than 16 million nodes, or a lattice that needs more memory than the card gives
  in one piece

## In Studio

The whole path in the page, with every step measured and the pictures drawn, on the same computer (2026-12-30), a million
nodes, 20 steps per picture on the card and 1 in the compiled core, which is the public page:

| Example | GPU, steps per second | CPU, steps per second |
|---|---|---|
| start:flocking | 650 | 6.8 |
| start:slime_mould | 175 | 3.4 |
| start:cell_sorting | 230 | not measured |
| start:quorum_sensing | 85 | not measured |
| start:spirals | 110 | not measured |

With individual cells, on a million nodes, while the population grows: zoo:clonal_go_or_grow 120 steps per second up to 3.2 million cells, start:evolution 50 with 6.9 million cells on the full lattice. Families and traits are measured in every step.

These are lower than what the table above gives, because each picture and its measurements pass through Python and JavaScript. A picture
of a million nodes is 1 MB for flocking; drawing it takes 2 to 5 ms of JavaScript and 8 to 28 ms until the card is done.

## Things to know

- Reading the state back takes about 3 to 7 ms on an 80 × 80 lattice and 25 to 160 ms at a million nodes, mostly in Python.
  If every step is looked at, a small lattice is therefore faster on the CPU (0.6 to 2 ms per step at 80 × 80).
- The first steps take 1 to 7 s at a million nodes (building tables, compiling shaders) and are not in the table.
- The card calculates in single precision. Fields agree with NumPy to about 1 part in 100,000 or better.
- In the browser, several models of a million nodes one after the other exhausted the memory of the page. Since 2026-12-30
  building one takes about half the memory, and six of them open and play in a row.

## Checks

- Every kind of random draw against its exact distribution, and field equations on 5 lattices with 4 kinds of edges
  against NumPy's exact solver: 72 tests pass on a software card; 68 of them were also run and pass on the Radeon (the other
  4 need the new compiled core, which that page does not have).
- All 30 examples against NumPy on the Radeon, 30 runs each, 840 comparisons of means: none differs. Two that were close to the limit were
  repeated with 200 new runs each and agree.
- Every built-in rule on hexagonal and cubic lattices, and with volume exclusion on square and 1D lattices, on a software card: none differs.
- The checks on the Radeon found an error that the software card does not show: it returned a tanh slightly above 1, so that a
  probability exceeded 1. Fixed.
- Individual cells: 190 combinations of rule, lattice, edges and with or without volume exclusion against NumPy, 40 runs each, on a
  software card: none differs (3D Moore with volume exclusion runs on the CPU). On the Radeon, 99 of the 104 tests pass; the other 5 start
  threads, which a page cannot, and were replaced by playing the examples in Studio.
