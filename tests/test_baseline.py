"""Physics checks, gradient regression, and evidence format. Run from repository root."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import warp as wp

from diffphys.config import Beam
from diffphys.diagnostics import strain_energy
from diffphys.gradient import check_gradient
from diffphys.simulation import simulate
from diffphys.solver import Model

wp.config.log_level = wp.LOG_WARNING
CASE = Beam.load("configs/probe.toml")


class TestPhysics(unittest.TestCase):
    def test_reject_bad_input(self):
        for kw in (dict(nx=0), dict(ny=1.5), dict(dt=0.1), dict(poisson=0.5),
                   dict(young=-1), dict(density=0), dict(speed=float("nan")), dict(sample_every=0)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                replace(CASE, **kw)

    def test_quadrature_and_mass(self):
        with wp.ScopedDevice("cpu"):
            m = Model(CASE)
            self.assertAlmostEqual(m.mass.sum(), CASE.density * CASE.length * CASE.height)
            self.assertEqual(m.quad.total_point_count(), 4 * CASE.nx * CASE.ny)
            self.assertEqual(len(np.unique(m.nodes)), len(m.xy))

    def test_rigid_motion(self):
        with wp.ScopedDevice("cpu"):
            m = Model(CASE)
            # Finite 90 degree rotation plus translation has no elastic response.
            du = m.xy @ np.array([[0., 1.], [-1., 0.]]) + 0.02 - m.xy
            u = wp.array(du, dtype=wp.vec2d)
            f = wp.empty_like(u)
            m.forces(u, f)
            np.testing.assert_allclose(f.numpy() * CASE.young, 0, atol=1e-8)
            self.assertAlmostEqual(strain_energy(CASE, du[m.nodes])[0], 0., places=10)

    def test_uniform_stretch_resultant(self):
        with wp.ScopedDevice("cpu"):
            m = Model(CASE)
            stretch = 1.1
            u = wp.array(m.xy * [stretch - 1, 0.], dtype=wp.vec2d)
            f = wp.empty_like(u)
            m.forces(u, f)
            internal = f.numpy()[m.nodes] * CASE.young
            lam, mu = CASE.lame
            p11 = mu * (stretch - 1 / stretch) + lam * np.log(stretch) / stretch
            self.assertAlmostEqual(internal[-1, :, 0].sum(), CASE.height * p11, places=7)
            np.testing.assert_allclose(internal[1:-1, 1:-1], 0, atol=1e-9)
            np.testing.assert_allclose(internal.sum(axis=(0, 1)), 0, atol=1e-9)

    def test_inverted_cell_rejected(self):
        u = np.zeros((CASE.nx + 1, CASE.ny + 1, 2))
        u[-1, -1, 0] = -CASE.length
        with self.assertRaises(FloatingPointError):
            strain_energy(CASE, u)

    def test_rest(self):
        run = simulate(replace(CASE, speed=0.0))
        np.testing.assert_array_equal(run.displacement, 0.0)
        np.testing.assert_array_equal(run.velocity, 0.0)
        self.assertIsNone(run.metadata["summary"]["max_abs_relative_energy_change"])

    def test_vibration_and_clamp(self):
        run = simulate(CASE)
        np.testing.assert_array_equal(run.displacement[:, 0], 0.0)
        np.testing.assert_array_equal(run.velocity[:, 0], 0.0)
        self.assertLess(run.metadata["summary"]["max_abs_relative_energy_change"], 0.002)
        self.assertGreater(run.trace[:, 4].min(), 0.9)
        self.assertAlmostEqual(run.trace[-1, 1], -0.0015704540209862641, delta=1e-11)

    def test_save_and_last_step(self):
        run = simulate(replace(CASE, steps=11))
        np.testing.assert_allclose(run.trace[:, 0], [0, CASE.dt * 8, CASE.dt * 11])
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "one"
            run.save(dest)
            with np.load(dest / "fields.npz") as z:
                np.testing.assert_array_equal(z["u"], run.displacement)
            self.assertEqual(json.loads((dest / "run.json").read_text())["case"]["steps"], 11)
            with self.assertRaises(FileExistsError):
                run.save(dest)

    def test_gradient_across_time_levels(self):
        for n in (17, 64):
            with self.subTest(steps=n):
                self.assertLess(check_gradient(replace(CASE, steps=n), "cpu")["relative_error"], 1e-5)

    def test_gradient_guard(self):
        with self.assertRaises(ValueError):
            check_gradient(replace(CASE, steps=257), "cpu")
        with self.assertRaises(ArithmeticError):
            check_gradient(replace(CASE, speed=0.), "cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_cuda_fields_and_gradient(self):
        ref, actual = simulate(CASE), simulate(CASE, "cuda:0")
        np.testing.assert_allclose(ref.displacement, actual.displacement, atol=1e-10, rtol=0)
        np.testing.assert_allclose(ref.velocity, actual.velocity, atol=1e-8, rtol=0)
        self.assertLess(check_gradient(CASE, "cuda:0")["relative_error"], 1e-5)
