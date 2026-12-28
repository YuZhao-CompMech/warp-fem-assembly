# A silent error in a multi-step gradient

**Symptom.** The derivative of the final tip displacement with respect to Young's modulus, after 64 steps on a
10 × 2 mesh with Warp 1.20.1:

| Method | d(tip)/dE (m/Pa) | Difference from central differences |
|---|---:|---:|
| Central differences, step 100 Pa | 2.38993 × 10⁻¹¹ | |
| Plain `wp.Tape` | 2.95268 × 10⁻¹¹ | 23.5 % |
| `FieldTape` (this repository) | 2.38993 × 10⁻¹¹ | 5 × 10⁻⁹ |

The forward results were correct on both CPU and GPU, and both devices gave the same wrong gradient. Comparing
devices could not reveal the error. Finite differences did.

**Cause.** `fem.integrate` reuses its cached argument structures. Each step changes the displacement field stored in
them. The tape keeps a reference to the structure, so during the backward pass every recorded step sees the field of
the last step.

**Fix.** `FieldTape` in `src/diffphys/gradient.py` copies the structures when a launch is recorded. The copies still
refer to the original arrays, so no simulation data are duplicated.

**Scope.** The `generic` and `dispatch` assemblies are affected. The `q1` kernels take plain arrays and give the
correct gradient with either tape. The fix is specific to this use of Warp 1.20.1 and should be tested again after
an upgrade.

Reproduce the error without changing any file:

```sh
python -c "import diffphys.gradient as g, warp as wp; g.FieldTape = wp.Tape; print(g.check_gradient(g.Beam.load('configs/probe.toml'), 'cpu'))"
```
