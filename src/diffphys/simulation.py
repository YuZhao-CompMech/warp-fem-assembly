"""Checked forward execution with periodic CPU diagnostics and portable outputs."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform

import numpy as np
import warp as wp

from .config import Beam
from .diagnostics import strain_energy, summarize
from .solver import Model


TRACE_HEADER = "time_s,tip_y_m,kinetic_j,elastic_j,min_j"


class ForwardStepper:
    """Forward-only double buffer. Each CUDA graph has fixed input/output pointers."""

    def __init__(self, model: Model, graph: bool = False):
        self.model = model
        u, v = model.state()
        self.states = ((u, v), (wp.empty_like(u), wp.empty_like(v)))
        self.force = wp.empty_like(u)
        self.young = wp.array([model.case.young], dtype=wp.float64)
        self.current = 0
        self.graphs = []
        if graph:
            if not u.device.is_cuda:
                raise ValueError("Graph replay requires a CUDA device")
            # Warm up JIT outside capture. Only the inactive buffer is written.
            self._launch(0)
            wp.synchronize_device(u.device)
            for src in (0, 1):
                with wp.ScopedCapture(device=u.device, force_module_load=False) as capture:
                    self._launch(src)
                self.graphs.append(capture.graph)

    def _launch(self, src):
        self.model.step(*self.states[src], self.young, self.force, *self.states[1 - src])

    def step(self):
        if self.graphs:
            wp.capture_launch(self.graphs[self.current])
        else:
            self._launch(self.current)
        self.current = 1 - self.current

    @property
    def state(self):
        return self.states[self.current]


def sample_frame(model, mass, step, raw_u, raw_v):
    """Host-only snapshot checks, shared with the isolated sampling benchmark."""
    case = model.case
    # Advanced indexing copies even when .numpy() aliases a CPU buffer.
    du, vel = raw_u[model.nodes], raw_v[model.nodes]
    if not (np.isfinite(du).all() and np.isfinite(vel).all()):
        raise FloatingPointError(f"Non-finite state at step {step}")
    if du[0].any() or vel[0].any():
        raise ArithmeticError(f"Moving clamp at step {step}")
    elastic, j_min = strain_energy(case, du)
    kinetic = 0.5 * np.sum(mass * np.sum(vel**2, axis=-1))
    tip = du[-1, [case.ny // 2, (case.ny + 1) // 2], 1].mean()
    return [step * case.dt, tip, kinetic, elastic, j_min], du, vel


@dataclass
class Trajectory:
    trace: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    metadata: dict

    def save(self, folder: Path):
        """Use a fresh directory so that evidence from another run survives."""
        folder.mkdir(parents=True, exist_ok=False)
        np.savetxt(folder / "trace.csv", self.trace, delimiter=",", header=TRACE_HEADER, comments="")
        np.savez_compressed(folder / "fields.npz", t=self.trace[:, 0],
                            u=self.displacement, v=self.velocity)
        (folder / "run.json").write_text(json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")


def simulate(case: Beam, device: str = "cpu", *, assembly="generic", graph=False) -> Trajectory:
    """Run a deterministic initial-value problem on one requested device."""
    rows, displacements, velocities = [], [], []
    with wp.ScopedDevice(device):
        model = Model(case, assembly=assembly)
        runner = ForwardStepper(model, graph)
        mass = model.mass[model.nodes]
        for step in range(case.steps + 1):
            if step:
                runner.step()
            if step % case.sample_every and step != case.steps:
                continue
            u, v = runner.state
            row, du, vel = sample_frame(model, mass, step, u.numpy(), v.numpy())
            rows.append(row)
            displacements.append(du)
            velocities.append(vel)
        trace = np.asarray(rows)
        info = dict(case=asdict(case), device=str(wp.get_device()), hardware=wp.get_device().name,
                    python=platform.python_version(), warp=wp.__version__, numpy=np.__version__,
                    precision="float64", assembly=assembly, graph=graph,
                    courant=case.courant, summary=summarize(trace))
        return Trajectory(trace, np.asarray(displacements), np.asarray(velocities), info)
