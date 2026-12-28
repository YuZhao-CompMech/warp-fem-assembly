"""Specialized assembly on uniform rectangular Q1 grids. Unit thickness, FP64."""
import numpy as np
import warp as wp


@wp.func
def piola_over_e(F: wp.mat22d, moduli: wp.vec2d):
    """Same compressible Neo-Hookean law for Warp FEM and the cell kernel."""
    J = wp.determinant(F)
    return moduli[1] * F + (moduli[0] * wp.log(J) - moduli[1]) * wp.transpose(wp.inverse(F))


@wp.kernel
def cell_forces(
    u: wp.array[wp.vec2d], nodes: wp.array2d[wp.int32],
    moduli: wp.vec2d, inv_h: wp.vec2d, points: wp.vec2d, weight: wp.float64,
    local: wp.array3d[wp.vec2d],
):
    # One thread per cell. Each stress serves all four nodes and both components.
    i, j = wp.tid()
    u00 = u[nodes[i, j]]
    u10 = u[nodes[i + 1, j]]
    u01 = u[nodes[i, j + 1]]
    u11 = u[nodes[i + 1, j + 1]]
    f00 = wp.vec2d()
    f10 = wp.vec2d()
    f01 = wp.vec2d()
    f11 = wp.vec2d()
    one = wp.float64(1.0)
    for k in range(4):
        xi = points[k % 2]
        eta = points[k // 2]
        # The x derivative of a Q1 basis varies with eta, the y derivative with xi.
        gx0 = (one - eta) * inv_h[0]
        gx1 = eta * inv_h[0]
        gy0 = (one - xi) * inv_h[1]
        gy1 = xi * inv_h[1]
        dx = gx0 * (u10 - u00) + gx1 * (u11 - u01)
        dy = gy0 * (u01 - u00) + gy1 * (u11 - u10)
        F = wp.mat22d(one + dx[0], dy[0], dx[1], one + dy[1])
        P = piola_over_e(F, moduli)
        f00 += P * wp.vec2d(-gx0, -gy0)
        f10 += P * wp.vec2d(gx0, -gy1)
        f01 += P * wp.vec2d(-gx1, gy0)
        f11 += P * wp.vec2d(gx1, gy1)

    local[0, i, j] = weight * f00
    local[1, i, j] = weight * f10
    local[2, i, j] = weight * f01
    local[3, i, j] = weight * f11


@wp.kernel
def gather_nodes(
    local: wp.array3d[wp.vec2d], nodes: wp.array2d[wp.int32], out: wp.array[wp.vec2d],
):
    # Single writer per node. Include the constrained edge so reactions survive.
    i, j = wp.tid()
    nx = local.shape[1]
    ny = local.shape[2]
    f = wp.vec2d()
    if i < nx and j < ny:
        f += local[0, i, j]
    if i > 0 and j < ny:
        f += local[1, i - 1, j]
    if i < nx and j > 0:
        f += local[2, i, j - 1]
    if i > 0 and j > 0:
        f += local[3, i - 1, j - 1]
    out[nodes[i, j]] = f


class RectangularQ1:
    """Two-pass assembly with an explicit scratch buffer for the forward path."""

    def __init__(self, case, nodes):
        self.shape = (case.nx, case.ny)
        self.nodes = wp.array(nodes.astype(np.int32), dtype=wp.int32)
        self.inv_h = wp.vec2d(case.nx / case.length, case.ny / case.height)
        self.points = wp.vec2d(0.5 - 1 / np.sqrt(12), 0.5 + 1 / np.sqrt(12))
        self.weight = case.length * case.height / (4 * case.nx * case.ny)
        self.scratch = wp.empty((4, *self.shape), dtype=wp.vec2d)

    def assemble(self, u, moduli, out):
        # Reverse mode needs separate cell contributions for each recorded time level.
        local = wp.empty_like(self.scratch, requires_grad=True) if out.requires_grad else self.scratch
        wp.launch(cell_forces, dim=self.shape,
                  inputs=[u, self.nodes, moduli, self.inv_h, self.points, self.weight], outputs=[local])
        wp.launch(gather_nodes, dim=self.nodes.shape, inputs=[local, self.nodes], outputs=[out])
