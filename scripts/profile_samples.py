"""Measure how much synchronous in-memory sampling costs on the optimized beam."""
import json
from dataclasses import replace
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from diffphys.config import Beam
from diffphys.simulation import simulate


def main():
    wp.config.log_level = wp.LOG_WARNING
    base = Beam.load("configs/beam.toml")
    intervals = [base.sample_every, 5 * base.sample_every, base.steps]
    modes = dict(device="cuda:0", assembly="q1", graph=True)
    reference = simulate(base, **modes)
    timings = {i: [] for i in intervals}
    for r in range(6):
        start_at = r % 3
        order = intervals[start_at:] + intervals[:start_at]
        for i in order if r < 3 else reversed(order):
            c = replace(base, sample_every=i)
            wp.synchronize_device(modes["device"])
            start = perf_counter()
            run = simulate(c, **modes)
            wp.synchronize_device(modes["device"])
            timings[i].append(1000 * (perf_counter() - start))
            # Compare retained frames, including the terminal state.
            indices = np.searchsorted(reference.trace[:, 0], run.trace[:, 0])
            for attr in ("trace", "displacement", "velocity"):
                np.testing.assert_array_equal(getattr(run, attr), getattr(reference, attr)[indices])
    print(json.dumps(dict(**modes, gpu=wp.get_device("cuda:0").name, warp=wp.__version__,
                          steps=base.steps, wall_ms=timings,
                          median_ms={i: median(samples) for i, samples in timings.items()}), indent=2))


if __name__ == "__main__":
    main()
