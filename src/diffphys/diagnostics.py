"""Independent NumPy checks on host snapshots. Arrays use [ix, iy, component]."""
import numpy as np

from .config import Beam


def strain_energy(c: Beam, u: np.ndarray) -> tuple[float, float]:
    """Integrate log-J energy at 2x2 Gauss points and check all Q1 corners."""
    dx = np.diff(u, axis=0) / (c.length / c.nx)
    dy = np.diff(u, axis=1) / (c.height / c.ny)

    def columns(xi, eta):
        # Columns of F minus I from edge slopes in the reference cell [0,1]^2.
        return ((1 - eta) * dx[:, :-1] + eta * dx[:, 1:],
                (1 - xi) * dy[:-1] + xi * dy[1:])

    def determinant(a, b):
        return (1 + a[..., 0]) * (1 + b[..., 1]) - a[..., 1] * b[..., 0]

    # det F is affine in cell coordinates for a bilinear rectangle map.
    j_min = min(determinant(*columns(i, j)).min() for i in (0, 1) for j in (0, 1))
    if j_min <= 0 or not np.isfinite(j_min):
        raise FloatingPointError("Invalid or inverted element at sampled state")
    lam, mu = c.lame
    points = 0.5 + np.array([-1, 1]) / np.sqrt(12)
    total = 0.0
    for xi in points:
        for eta in points:
            a, b = columns(xi, eta)
            log_j = np.log(determinant(a, b))
            i1_minus_2 = 2 * (a[..., 0] + b[..., 1]) + (a*a + b*b).sum(axis=-1)
            total += (0.5 * mu * (i1_minus_2 - 2 * log_j) + 0.5 * lam * log_j**2).sum()
    return float(total * c.length * c.height / (4 * c.nx * c.ny)), float(j_min)


def summarize(trace: np.ndarray) -> dict:
    """Columns are defined by TRACE_HEADER. All extrema refer to saved frames."""
    t, tip, kinetic, elastic, j_min = trace.T
    energy = kinetic + elastic
    drift = np.max(np.abs(energy - energy[0]))
    return dict(frames=len(t), duration_s=float(t[-1]), min_tip_m=float(tip.min()),
                max_tip_m=float(tip.max()), final_tip_m=float(tip[-1]),
                min_j=float(j_min.min()), initial_energy_j=float(energy[0]),
                max_abs_relative_energy_change=float(drift / energy[0]) if energy[0] > 0 else None)
