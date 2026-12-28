"""Generate fresh baseline measurements. No profiling or speedup inference here."""
import argparse
from dataclasses import asdict, replace
import json
from math import pi, sin, sqrt
from pathlib import Path

import numpy as np
import warp as wp

from diffphys.config import Beam
from diffphys.gradient import check_gradient
from diffphys.simulation import simulate
from diffphys.solver import Model


def axial_error(base, nx):
    """Small axial mode, nu=0. Compare the 2D nonlinear computation with the linear limit."""
    c = replace(base, nx=nx, ny=nx // 5, poisson=0.0, dt=1e-5, steps=300, speed=1e-4)
    wave_number = pi / (2 * c.length)
    omega = wave_number * sqrt(c.young / c.density)
    exact = c.speed * sin(omega * c.dt * c.steps) / omega
    with wp.ScopedDevice("cpu"):
        model = Model(c)
        model.initial_v[:, 0] = c.speed * np.sin(wave_number * model.xy[:, 0])
        model.initial_v[:, 1] = 0.0
        u, v = model.state()
        f, u1, v1 = (wp.empty_like(u) for _ in range(3))
        young = wp.array([c.young], dtype=wp.float64)
        for _ in range(c.steps):
            model.step(u, v, young, f, u1, v1)
            u, u1, v, v1 = u1, u, v1, v
        computed = float(u.numpy()[model.nodes[-1], 0].mean())
    return dict(nx=c.nx, ny=c.ny, exact_linear_m=exact, computed_m=computed,
                relative_error=abs(computed / exact - 1))


def tip(case):
    return float(simulate(replace(case, sample_every=case.steps)).trace[-1, 1])


def refinement(values):
    a, b, c = values
    return dict(tip_m=values, successive_difference_ratio=abs((a - b) / (b - c)))


def verify(out: Path, cuda: bool):
    base = Beam.load("configs/beam.toml")
    probe = Beam.load("configs/probe.toml")
    out.mkdir(parents=True, exist_ok=False)
    report = {"gradient_case": asdict(probe)}
    runs = {}
    for device in (["cpu", "cuda:0"] if cuda else ["cpu"]):
        label = "cpu" if device == "cpu" else "gpu"
        run = simulate(base, device)
        runs[label] = run
        run.save(out / label)
        gradients = [check_gradient(probe, device, h) for h in (1e-3, 1e-4, 1e-5)]
        report[label] = dict(**run.metadata, gradients=gradients)
    if cuda:
        report["max_device_difference"] = {
            key: float(np.max(np.abs(getattr(runs["cpu"], key) - getattr(runs["gpu"], key))))
            for key in ("displacement", "velocity")
        }
    report["axial"] = [axial_error(base, n) for n in (5, 10, 20, 40)]
    report["beam_space"] = refinement([
        tip(replace(base, nx=n, ny=n // 5, steps=1000)) for n in (10, 20, 40)
    ])
    report["beam_time"] = refinement([
        tip(replace(probe, dt=probe.dt / k, steps=probe.steps * k)) for k in (1, 2, 4)
    ])
    checks = {
        "energy": all(report[k]["summary"]["max_abs_relative_energy_change"] < 0.002 for k in runs),
        "gradient": all(g["relative_error"] < 1e-5 for k in runs for g in report[k]["gradients"]),
        "axial": all(a["relative_error"] > b["relative_error"] for a, b in
                     zip(report["axial"], report["axial"][1:])) and report["axial"][-1]["relative_error"] < 1e-4,
        "beam_space": report["beam_space"]["successive_difference_ratio"] > 1,
        "beam_time": report["beam_time"]["successive_difference_ratio"] > 1,
    }
    if cuda:
        delta = report["max_device_difference"]
        checks["device"] = delta["displacement"] < 1e-10 and delta["velocity"] < 1e-8
    report["checks"] = checks
    (out / "baseline.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(checks)
    if not all(checks.values()):
        raise SystemExit("Check the recorded diagnostics before accepting the baseline")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    verify(args.out, args.cuda)
