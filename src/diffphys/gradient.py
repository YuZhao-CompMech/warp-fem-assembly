"""Small, memory-bounded check of the full discrete map, including FEM assembly."""
from contextlib import nullcontext

import numpy as np
import warp as wp

from .config import Beam
from .solver import Model


class FieldTape(wp.Tape):
    """Keep each step's FEM field binding intact with Warp 1.20.1.

    fem.integrate reuses its argument structs. Snapshot the descriptors on
    record. Struct.to(same_device) keeps the actual device arrays by reference.
    """

    def record_launch(self, kernel, dim, max_blocks, inputs, outputs, device, block_dim=0, metadata=None):
        bound = [a.to(device) if wp.types.is_struct(a) else a for a in inputs]
        super().record_launch(kernel, dim, max_blocks, bound, outputs, device, block_dim, metadata)


@wp.kernel
def read_tip(u: wp.array[wp.vec2d], a: int, b: int, out: wp.array[wp.float64]):
    out[0] = wp.float64(0.5) * (u[a][1] + u[b][1])


def _tip(model: Model, modulus: float, differentiate: bool):
    """Fresh time levels are essential during Tape replay. Never record the ping-pong path."""
    young = wp.array([modulus], dtype=wp.float64, requires_grad=differentiate)
    u, v = model.state(grad=differentiate)
    tip = wp.zeros(1, dtype=wp.float64, requires_grad=differentiate)
    tape = FieldTape() if differentiate else None

    with tape if differentiate else nullcontext():
        for _ in range(model.case.steps):
            force, u1, v1 = (wp.empty_like(u, requires_grad=differentiate) for _ in range(3))
            model.step(u, v, young, force, u1, v1)
            u, v = u1, v1
        ny = model.case.ny
        a, b = model.nodes[-1, [ny // 2, (ny + 1) // 2]]
        wp.launch(read_tip, dim=1, inputs=[u, int(a), int(b)], outputs=[tip])
    if differentiate:
        tape.backward(loss=tip)
    return float(tip.numpy()[0]), float(young.grad.numpy()[0]) if differentiate else None


def check_gradient(case: Beam, device: str, relative_step=1e-4, *, assembly="generic") -> dict:
    """Compare the terminal mid-tip dy/dE to a centered finite difference, in m/Pa."""
    if case.steps > 256 or (case.nx + 1) * (case.ny + 1) * case.steps > 500_000:
        raise ValueError("This short Tape probe is for small cases only")
    if not 0 < relative_step < 1:
        raise ValueError("Expected 0 < relative_step < 1")
    with wp.ScopedDevice(device):
        model = Model(case, assembly=assembly)
        e, h = case.young, relative_step * case.young
        y, ad = _tip(model, e, True)
        plus, _ = _tip(model, e + h, False)
        minus, _ = _tip(model, e - h, False)
    fd = (plus - minus) / (2 * h)
    if not np.all(np.isfinite([y, ad, fd])) or abs(fd * e) < 1e-12:
        raise ArithmeticError("Invalid state or insufficient sensitivity for a relative test")
    return dict(tip_m=y, ad_m_per_pa=ad, fd_m_per_pa=fd, perturbation_pa=h,
                relative_error=abs(ad - fd) / abs(fd))
