# Assembly: derivation, measurements and limits

Hardware: GTX 1650 Ti (4 GB), Ryzen 5 4600H, Windows 11. Software: Warp 1.20.1, Python 3.14, FP64.
Data: `results/profile_run1.json` to `profile_run3.json`, written by `scripts/profile_gpu.py`.

## 1. Where the time goes

Device time per step with the default assembly, in µs (run 1, measured separately from the wall-clock times):

| Elements | Clear | Internal force | Node update | Force share, runs 1 / 2 / 3 |
|---:|---:|---:|---:|---|
| 180 | 3.7 | 161.4 | 4.6 | 95.1 / 95.6 / 91.8 % |
| 2,880 | 3.7 | 300.9 | 4.7 | 97.3 / 97.2 / 97.3 % |
| 11,520 | 4.4 | 886.6 | 7.6 | 98.7 / 98.7 / 98.7 % |

Removing the node update entirely would save under 1 % on the largest mesh, so the force assembly had to change.

Python launch time is not the main cost there. Graph replay cut the time spent submitting work from 147 to 7 µs
per step in run 1, but the full step only went from 895 to 888 µs. The GPU was already busy while Python submitted.

## 2. The element force

The force from element *e* on its local node *a* is

$$
f_a^e=\sum_{q=1}^{4} P(F_q)\,\nabla_X N_a(X_q)\,\frac{h_x h_y}{4},
\qquad F_q=I+\sum_{b=1}^{4}u_b\otimes\nabla_X N_b(X_q).
$$

The stress *P* depends on the Gauss point *q* and not on the receiving node *a*.

| Assembly | Work of one thread | Stress evaluations per element |
|---|---|---:|
| `generic` (default) | One node and one component, looping over neighboring elements and Gauss points | 32 |
| `dispatch` (built in) | First the Gauss points, then the distribution to nodes | fewer, with temporary storage |
| `q1` (this repository) | First one element, then one node | 4 |

In `q1.py`, `cell_forces` computes four stresses per element and stores four nodal vectors. `gather_nodes` then
adds up to four stored vectors for each node. Each node has one writer, so no atomic operations are needed.
The default assembly has no write conflicts either, so the gain comes from less arithmetic and not from fewer atomics.

The price is a scratch array of 64 bytes per element, 737,280 bytes on the largest mesh.

## 3. Graph replay needs two graphs

The solver swaps two state buffers: one step reads A and writes B, the next reads B and writes A. A CUDA graph
stores array addresses, so replaying a single graph would keep reading the same input. `ForwardStepper` records one
graph for each direction and alternates them. A test compares runs with an odd number of steps against the CPU.

## 4. Why the whole simulation gains 3.9× and not 9×

The default case is small (180 elements), saves 241 frames and checks each one on the CPU. Over three runs
(12 timings), the median time fell from 1,164 to 302 ms.

| Frames saved | Time with the cell kernel and graph replay |
|---:|---:|
| 241 | 300 ms |
| 49 | 201 ms |
| 2 | 173 ms |

About 40 % of the fast run is copying, checking and storing frames (`results/sampling.json`). The next step would be
to keep several frames on the GPU and copy them together.

## 5. Measurement protocol

- Every variant starts from the same state and runs 128 steps of 2.5 µs per timing.
- Each run has 2 warm-ups and 12 timings per variant. The order of the variants rotates and then reverses.
- The GPU is synchronized before the clock starts and before it stops.
- Setup, compilation, graph capture and output are excluded, except in section 4, which includes setup and checks.
- After each timing the final state is compared with the default assembly.
- The code hashes stored in the three result files are identical.

Runs 1 and 2 are from December 17, 2026 and run 3 is from December 22.

## 6. Limits

- One laptop GPU, with clocks not locked and a desktop running.
- No hardware counters were collected, so no claim is made about memory bandwidth or cache behavior.
- Deformed reference meshes, higher-order elements and unstructured meshes would need a different kernel.
