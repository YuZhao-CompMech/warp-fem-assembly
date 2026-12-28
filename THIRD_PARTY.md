# Third-party software and provenance

No third-party source code, binaries or data are included in this repository.

| Dependency | Use | License |
|---|---|---|
| [NVIDIA Warp 1.20.1](https://github.com/NVIDIA/warp/tree/v1.20.1) | FEM operators, CPU and CUDA runtime, automatic differentiation | [Apache-2.0](https://github.com/NVIDIA/warp/blob/v1.20.1/LICENSE.md), with separate terms for bundled libraries |
| [NumPy 2.5.5](https://pypi.org/project/numpy/2.5.5/) | Arrays and independent checks | BSD-3-Clause |
| [Matplotlib 3.10.7](https://matplotlib.org/3.10.7/project/license.html) | Figures, optional | Matplotlib license |

The Warp FEM examples informed the use of the API. The strain energy follows the definition in the
[FEniCSx hyperelasticity example](https://docs.fenicsproject.org/dolfinx/main/cpp/demos/demo_hyperelasticity.html),
which is not used as code.

This repository is licensed under [Apache-2.0](LICENSE).
