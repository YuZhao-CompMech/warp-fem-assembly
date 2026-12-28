"""Compare three FP64 assemblies with/without CUDA Graph replay on the same GPU."""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import warp as wp

from diffphys.config import Beam
from diffphys.gradient import check_gradient
from diffphys.simulation import ForwardStepper, sample_frame, simulate
from diffphys.solver import ASSEMBLIES, Model

DEVICE = "cuda:0"
MODES = {a + ("+graph" if g else ""): (a, g) for a in ASSEMBLIES for g in (False, True)}


def stats(samples):
    q1, mid, q3 = np.percentile(samples, [25, 50, 75])
    return {"median": mid, "iqr": q3 - q1, "samples": samples}


def errors(candidate, reference):
    delta = [float(np.max(np.abs(a - b))) for a, b in zip(candidate, reference, strict=True)]
    if not np.isfinite(delta).all() or delta[0] > 1e-10 or delta[1] > 1e-8:
        raise ArithmeticError(f"Fields diverged from generic GPU assembly: {delta}")
    return delta


def run_steps(runner, count):
    for _ in range(count):
        runner.step()


def kernel_times(runner, count=64, repeats=3):
    """Separate instrumented pass. Times are CUDA activity durations, not wall times."""
    totals = defaultdict(list)
    for _ in range(repeats):
        wp.timing_begin()
        try:
            run_steps(runner, count)
        finally:
            activities = wp.timing_end()
        calls = defaultdict(list)
        for event in activities:
            calls[event.name].append(1000 * event.elapsed)
        for name, values in calls.items():
            if len(values) != count:
                raise RuntimeError(f"Unexpected launch count for {name}: {len(values)}")
            totals[name].append(sum(values) / count)
    if not totals or any(len(v) != repeats for v in totals.values()):
        raise RuntimeError("Incomplete CUDA activity data")
    return {name: stats(values) for name, values in totals.items()}


def memory_report(case, assembly, graph):
    # Capture a separate Warp allocation trace. No process-wide VRAM claims.
    reports = []
    with wp.ScopedMemoryTracker("forward", report_func=reports.append) as tracker:
        tracker.clear()
        runner = ForwardStepper(Model(case, assembly), graph)
        run_steps(runner, 8)
        wp.synchronize_device(DEVICE)
    return reports[0].split("Live allocations:")[0].strip()


def sampling(runner):
    """Sample a completed state repeatedly so copies never wait on queued steps."""
    model = runner.model
    mass = model.mass[model.nodes]
    u, v = runner.state
    wp.synchronize_device(DEVICE)
    copies, checks = [], []
    for _ in range(33):
        start = perf_counter()
        a, b = u.numpy(), v.numpy()
        copied = perf_counter()
        sample_frame(model, mass, model.case.steps, a, b)
        end = perf_counter()
        copies.append((copied - start) * 1e6)
        checks.append((end - copied) * 1e6)
    return dict(copy_us=stats(copies[1:]), cpu_checks_us=stats(checks[1:]))


def compare(case):
    runners = {key: ForwardStepper(Model(case, a), g) for key, (a, g) in MODES.items()}
    initial = wp.clone(runners["generic"].state[1])
    raw = {key: defaultdict(list) for key in MODES}
    names = list(MODES)
    # Rotate order over a complete cycle, then reverse it. Reset outside timing.
    for r in range(-2, 2 * len(names)):
        offset = r % len(names)
        order = names[offset:] + names[:offset]
        if r >= len(names):
            order.reverse()
        for key in order:
            runner = runners[key]
            runner.current = 0
            u, v = runner.state
            u.zero_()
            wp.copy(v, initial)
            wp.synchronize_device(DEVICE)
            start = perf_counter()
            run_steps(runner, case.steps)
            submitted = perf_counter()
            wp.synchronize_device(DEVICE)
            end = perf_counter()
            fields = tuple(x.numpy() for x in runner.state)
            if key == "generic" and r == -2:
                reference = fields
            if r >= 0:
                raw[key]["wall"].append((end - start) * 1e6 / case.steps)
                raw[key]["submit"].append((submitted - start) * 1e6 / case.steps)
                raw[key]["errors"].append(errors(fields, reference))

    result = {}
    for key, (a, g) in MODES.items():
        row = raw[key]
        item = dict(wall_us=stats(row["wall"]), submit_us=stats(row["submit"]),
                    max_abs_uv=np.max(row["errors"], axis=0).tolist(),
                    speedup=np.median(raw["generic"]["wall"]) / np.median(row["wall"]),
                    memory=memory_report(case, a, g))
        if not g:
            item["activity_us"] = kernel_times(runners[key])
        result[key] = item
        print(f"{case.nx:3} {key:16} {item['wall_us']['median']:8.2f} us/step  {item['speedup']:.2f}x")
    return dict(case=asdict(case), modes=result, sampling=sampling(runners["q1+graph"]))


def full_run(case):
    """Time in-memory trajectory production including graph setup and every diagnostic."""
    modes = ["generic", "q1+graph"]
    raw = defaultdict(list)
    deltas, trace_errors = [], []
    for r in range(4):
        for key in (modes if r % 2 == 0 else reversed(modes)):
            a, g = MODES[key]
            wp.synchronize_device(DEVICE)
            start = perf_counter()
            traj = simulate(case, DEVICE, assembly=a, graph=g)
            wp.synchronize_device(DEVICE)
            raw[key].append((perf_counter() - start) * 1000)
            fields = (traj.displacement, traj.velocity)
            if key == "generic" and r == 0:
                reference = fields
                trace = traj.trace
            deltas.append(errors(fields, reference))
            np.testing.assert_allclose(traj.trace, trace, atol=1e-10, rtol=1e-9)
            trace_errors.append(np.max(np.abs(traj.trace - trace), axis=0))
    return dict(case=asdict(case), frames=len(trace), wall_ms={k: stats(raw[k]) for k in modes},
                speedup=np.median(raw["generic"]) / np.median(raw["q1+graph"]),
                max_abs_uv=np.max(deltas, axis=0).tolist(),
                max_abs_trace=np.max(trace_errors, axis=0).tolist())


def profile():
    wp.config.log_level = wp.LOG_WARNING
    base = Beam.load("configs/beam.toml")
    probe = Beam.load("configs/probe.toml")
    files = [Path(__file__), *sorted(Path("src/diffphys").glob("*.py"))]
    digests = {p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
    with wp.ScopedDevice(DEVICE):
        report = dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                      warp=wp.__version__, gpu=wp.get_device().name, precision="FP64", sha256=digests,
                      warmups=2, repeats=12, activity_steps=64, activity_batches=3, meshes=[])
        for n in (30, 120, 240):
            case = replace(base, nx=n, ny=n // 5, steps=128, dt=2.5e-6, sample_every=128)
            report["meshes"].append(compare(case))
        report["trajectory"] = full_run(base)
        report["gradient_case"] = asdict(probe)
        grads = {a: check_gradient(probe, DEVICE, assembly=a) for a in ASSEMBLIES}
        for g in grads.values():
            if g["relative_error"] > 1e-5:
                raise ArithmeticError("Failed centered difference check")
            np.testing.assert_allclose(g["ad_m_per_pa"], grads["generic"]["ad_m_per_pa"], rtol=1e-7, atol=0)
        report["gradients"] = grads
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh path")
    report = profile()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Full-run speedup", report["trajectory"]["speedup"])
