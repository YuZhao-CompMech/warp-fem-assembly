"""Compare optimized paths against the original weak form and an independent energy."""
from dataclasses import replace
import unittest

import numpy as np
import warp as wp

from diffphys.config import Beam
from diffphys.diagnostics import strain_energy
from diffphys.gradient import check_gradient
from diffphys.simulation import simulate
from diffphys.solver import ASSEMBLIES, Model

wp.config.log_level = wp.LOG_WARNING
PROBE = Beam.load("configs/probe.toml")


def force_field(case, perturbation, assembly):
    model = Model(case, assembly=assembly)
    raw = np.empty_like(model.xy)
    raw[model.nodes] = perturbation
    u = wp.array(raw, dtype=wp.vec2d)
    f = wp.empty_like(u)
    f.fill_(wp.vec2d(42.0))  # Catch missing writes, including boundary nodes.
    model.forces(u, f)
    return case.young * f.numpy()[model.nodes]


class TestAssembly(unittest.TestCase):
    def check_force(self, device):
        rng = np.random.default_rng(20261217)
        with wp.ScopedDevice(device):
            for nx, ny in ((1, 1), (7, 3), (30, 6)):
                c = replace(PROBE, nx=nx, ny=ny, dt=1e-5, poisson=0.23)
                u = rng.normal(size=(nx + 1, ny + 1, 2)) * 8e-5
                ref = force_field(c, u, "generic")
                for mode in ("q1", "dispatch"):
                    with self.subTest(mode=mode, mesh=(nx, ny)):
                        f = force_field(c, u, mode)
                        np.testing.assert_allclose(f, ref, rtol=1e-10, atol=1e-8)
                        np.testing.assert_allclose(f.sum(axis=(0, 1)), 0, atol=1e-8)

    def test_force_parity_cpu(self):
        self.check_force("cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_force_parity_cuda(self):
        self.check_force("cuda:0")

    def test_virtual_work(self):
        # Non-square cells. Differentiate the independent integrated energy.
        c = replace(PROBE, nx=7, ny=3)
        rng = np.random.default_rng(2026)
        u = rng.normal(size=(8, 4, 2)) * 1e-4
        w = rng.normal(size=u.shape) * 1e-4
        h = 1e-4
        with wp.ScopedDevice("cpu"):
            work = np.sum(force_field(c, u, "q1") * w)
        derivative = (strain_energy(c, u + h*w)[0] - strain_energy(c, u - h*w)[0]) / (2*h)
        np.testing.assert_allclose(work, derivative, rtol=1e-7, atol=1e-8)

    def test_invalid_modes(self):
        with self.assertRaises(ValueError):
            simulate(PROBE, "cpu", graph=True)
        with self.assertRaises(ValueError):
            simulate(PROBE, "cpu", assembly="unknown")

    def check_grad(self, device):
        c = replace(PROBE, nx=7, ny=3, steps=37)
        ref = check_gradient(c, device)
        for mode in ("q1", "dispatch"):
            result = check_gradient(c, device, assembly=mode)
            self.assertLess(result["relative_error"], 1e-5)
            np.testing.assert_allclose(result["ad_m_per_pa"], ref["ad_m_per_pa"], rtol=1e-7, atol=0)

    def test_grad_cpu(self):
        self.check_grad("cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_grad_cuda(self):
        self.check_grad("cuda:0")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_capture_and_odd_tail(self):
        c = replace(PROBE, nx=7, ny=3, steps=29, sample_every=3)
        ref = simulate(c, "cpu")
        for assembly in ASSEMBLIES:
            for graph in (False, True):
                with self.subTest(assembly=assembly, graph=graph):
                    run = simulate(c, "cuda:0", assembly=assembly, graph=graph)
                    np.testing.assert_allclose(run.trace, ref.trace, atol=1e-10, rtol=1e-9)
                    np.testing.assert_allclose(run.displacement, ref.displacement, atol=1e-10, rtol=0)
                    np.testing.assert_allclose(run.velocity, ref.velocity, atol=1e-8, rtol=0)
