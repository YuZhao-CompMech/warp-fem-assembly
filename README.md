# Faster finite element assembly on a GPU with NVIDIA Warp

An explicit, nonlinear finite element solver in Python, used to answer one question: where does a
GPU time step go, and how much of it is avoidable? The internal force assembly took more than 98 % of
the device time. Replacing it made each step **9 times faster on the same GPU**, with the same results
to round-off.

![Time per step for each assembly method and mesh size](figures/assembly.png)

- **Speed:** 902 µs to 100 µs per step at 11,520 elements in double precision, on a GTX 1650 Ti.
  Against the fastest assembly option built into Warp, the gain is 4.9 times.
- **Whole simulation:** a 6,000-step run with 241 saved frames and all checks is 3.9 times faster.
- **Gradients:** a silent 23.5 % error in the automatic derivative was found with finite differences,
  traced and fixed. The two now agree to 5 × 10⁻⁹.
- **Tests:** 18 tests, 14 on the CPU and 4 that need CUDA.

## Problem

A soft cantilever (100 × 20 mm, plane strain, compressible Neo-Hookean) is released with an initial
bending velocity and vibrates freely. The solver uses the total Lagrangian form, four-node elements
with 2 × 2 Gauss points, a lumped mass, symplectic Euler time steps and FP64.

![Deformed mesh, tip displacement and energy change](figures/beam.png)

## What was slow, and what changed

The weak form is written once with Warp FEM. Its default assembly visits every node and component and
evaluates the full integrand each time, so one element computes its stress 32 times per step:
4 nodes × 2 components × 4 Gauss points. The stress depends only on the Gauss point, so 4 are enough.

| Step | Change | 11,520 elements |
|---|---|---:|
| 0 | Default Warp FEM assembly | 902 µs |
| 1 | One thread per element computes 4 stresses and writes 4 nodal forces. A second pass sums them, with one writer per node | 110 µs |
| 2 | Replay the step as a recorded CUDA graph instead of launching kernels from Python | 100 µs |

At 180 elements the order of importance flips. The kernels are so short that launching them from Python
dominates, and graph replay alone takes the new kernel from 114 to 28 µs.

| Time per step (µs) | 180 elements | 2,880 | 11,520 |
|---|---:|---:|---:|
| Default assembly | 158.6 | 306.6 | 902.0 |
| Default, graph replay | 156.8 | 302.3 | 893.0 |
| Built-in two-pass (`dispatch`) | 352.7 | 358.8 | 504.1 |
| Built-in two-pass, graph replay | 39.7 | 145.7 | 493.3 |
| Cell kernel (`q1`) | 113.8 | 114.4 | 110.0 |
| **Cell kernel, graph replay** | **28.2** | **36.6** | **99.9** |
| Speed-up over the default | 5.6× | 8.4× | 9.0× |
| Speed-up over the best built-in option | 1.4× | 4.0× | 4.9× |

Medians of 36 timings from three runs on two days. The speed-up in the single runs was 9.00, 8.94 and 9.11 at
11,520 elements. All rows use the same GPU, so this is not a CPU comparison. Timings exclude compilation and
output, and the clock stops only after the GPU has finished. The derivation, the measurement protocol and the
limits are in [docs/assembly.md](docs/assembly.md).

## Is it still correct?

- All six variants end in the same state as the default, within 3 × 10⁻¹⁹ m and 3 × 10⁻¹⁴ m/s.
- The assembled force equals the derivative of an independent NumPy strain energy.
- A small axial vibration converges to the analytical solution: the error falls from 0.36 % with 5 elements
  along the beam to 0.006 % with 40.
- Mechanical energy stays within 0.07 % over 6,000 steps.

## The wrong gradient

Differentiating a 64-step run with a plain `wp.Tape` gave a tip sensitivity 23.5 % away from central
differences, on both CPU and GPU, while the forward results were correct. Warp FEM 1.20.1 reuses its
argument objects between steps, so the recorded steps all pointed to the last displacement field.
Copying those objects when each step is recorded fixes it. The cell kernel does not use them and was
never affected. See [docs/autodiff.md](docs/autodiff.md).

## Use

Python 3.12 to 3.14. A CUDA GPU is needed only for the timings. Tested on Windows 11 with CUDA, and on
Linux without a GPU.

```sh
pip install -e .[plot]
python -m unittest discover -s tests -v
python scripts/verify.py --out results/my-check                 # add --cuda on a GPU
python -m diffphys.cli run --device cpu --assembly q1
python -m diffphys.cli run --device cuda:0 --assembly q1 --graph
python -m diffphys.cli gradcheck --device cpu
python scripts/profile_gpu.py --out results/my-profile.json     # needs CUDA
python figures/make_figure.py                                   # figures/assembly.png
python scripts/plot.py results/my-check/cpu results/my-beam.png # figures/beam.png
```

| Path | Content |
|---|---|
| `src/diffphys/q1.py` | The element kernel and the nodal sum |
| `src/diffphys/solver.py` | Weak form, time step and choice of assembly |
| `src/diffphys/simulation.py` | Graph capture and replay, sampling |
| `src/diffphys/gradient.py` | The corrected tape and the finite-difference check |
| `scripts/` | Profiling, sampling and verification |
| `results/` | Raw timings and checks behind every number above |

## Limits

- The cell kernel works only for uniform rectangular grids of four-node elements. The Warp FEM form is general.
- All timings come from one laptop GPU. Another card may have a different bottleneck.
- Graph replay covers the forward run only. The speed of the backward pass was not measured.
- There is no contact, damping or plasticity, and no comparison with experiments.

## Origins and license

NVIDIA Warp (Apache-2.0) provides the finite element operators, the kernel compiler and automatic
differentiation. This repository adds the beam model, the element kernel, the graph-replay stepper, the tape
correction, the checks and the measurements. See [THIRD_PARTY.md](THIRD_PARTY.md).
Licensed under [Apache-2.0](LICENSE).
