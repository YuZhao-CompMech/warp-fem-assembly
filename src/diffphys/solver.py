"""Total-Lagrangian Q1 dynamics with reference and specialized force assembly."""
import numpy as np
import warp as wp
import warp.fem as fem

from .config import Beam
from .q1 import RectangularQ1, piola_over_e

ASSEMBLIES = ("generic", "dispatch", "q1")


@fem.integrand
def internal_form(s: fem.Sample, u: fem.Field, test: fem.Field, moduli: wp.vec2d):
    """Positive internal force per unit Young's modulus at fixed Poisson ratio."""
    F = wp.identity(n=2, dtype=wp.float64) + fem.grad(u, s)
    P = piola_over_e(F, moduli)
    return wp.ddot(P, fem.grad(test, s))


@wp.kernel
def advance(
    u: wp.array[wp.vec2d], v: wp.array[wp.vec2d], residual: wp.array[wp.vec2d],
    inv_mass: wp.array[wp.float64], young: wp.array[wp.float64], dt: wp.float64,
    next_u: wp.array[wp.vec2d], next_v: wp.array[wp.vec2d],
):
    i = wp.tid()
    if inv_mass[i] == wp.float64(0.0):
        next_v[i] = wp.vec2d()
        next_u[i] = wp.vec2d()
    else:
        velocity = v[i] - (dt * young[0] * inv_mass[i]) * residual[i]
        next_v[i] = velocity
        next_u[i] = u[i] + dt * velocity


class Model:
    """Built on the active Warp device. All evolving quantities live in separate arrays."""

    def __init__(self, case: Beam, assembly: str = "generic"):
        if assembly not in ASSEMBLIES:
            raise ValueError(f"Unknown assembly {assembly!r}")
        self.assembly = assembly
        self.case = case
        c = case
        grid = fem.Grid2D(res=wp.vec2i(c.nx, c.ny), bounds_hi=wp.vec2d(c.length, c.height),
                          scalar_type=wp.float64)
        cells = fem.Cells(grid)
        self.quad = fem.RegularQuadrature(cells, order=2, family=fem.Polynomial.GAUSS_LEGENDRE)
        self.space = fem.make_polynomial_space(grid, dtype=wp.vec2d, degree=1)
        self.test = fem.make_test(space=self.space, domain=cells)
        self.field = self.space.make_field()
        self.xy = self.space.node_positions().numpy().copy()
        x, y = self.xy.T
        # Derive topology from the actual FEM node coordinates, independent of numbering.
        ix = np.rint(x * c.nx / c.length).astype(int)
        iy = np.rint(y * c.ny / c.height).astype(int)
        self.nodes = np.empty((c.nx + 1, c.ny + 1), dtype=int)
        self.nodes[ix, iy] = np.arange(x.size)
        self.q1 = RectangularQ1(c, self.nodes) if assembly == "q1" else None
        wx = np.where((ix == 0) | (ix == c.nx), 0.5, 1.0)
        wy = np.where((iy == 0) | (iy == c.ny), 0.5, 1.0)
        self.mass = (c.density * c.length * c.height / (c.nx * c.ny)) * wx * wy
        self.inv_mass = wp.array(np.where(ix == 0, 0.0, 1.0 / self.mass), dtype=wp.float64)
        self.moduli = wp.vec2d(*(k / c.young for k in c.lame))
        xi = x / c.length
        phi = xi**2 * (3 - xi) / 2
        slope = 1.5 * xi * (2 - xi) / c.length
        self.initial_v = c.speed * np.column_stack(((y - c.height / 2) * slope, -phi))

    def state(self, grad=False):
        u = wp.zeros(len(self.xy), dtype=wp.vec2d, requires_grad=grad)
        v = wp.array(self.initial_v, dtype=wp.vec2d, requires_grad=grad)
        return u, v

    def forces(self, u, out):
        """Assemble without material scale. The field binds the input for this launch."""
        if self.q1 is not None:
            self.q1.assemble(u, self.moduli, out)
            return
        self.field.dof_values = u
        fem.integrate(internal_form, fields={"u": self.field, "test": self.test},
                      values={"moduli": self.moduli}, quadrature=self.quad,
                      assembly=self.assembly, output=out, output_dtype=wp.vec2d,
                      kernel_options={"enable_backward": True})

    def step(self, u, v, young, force, next_u, next_v):
        self.forces(u, force)
        wp.launch(advance, dim=len(self.xy),
                  inputs=[u, v, force, self.inv_mass, young, self.case.dt],
                  outputs=[next_u, next_v])
