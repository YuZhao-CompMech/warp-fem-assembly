"""One SI-unit case definition, shared by CLI and tests."""
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Beam:
    length: float
    height: float
    density: float
    young: float
    poisson: float
    speed: float
    nx: int
    ny: int
    dt: float
    steps: int
    sample_every: int

    @classmethod
    def load(cls, path: str | Path) -> "Beam":
        with Path(path).open("rb") as stream:
            return cls(**tomllib.load(stream)["beam"])

    def __post_init__(self):
        for k in ("nx", "ny", "steps", "sample_every"):
            if type(getattr(self, k)) is not int or getattr(self, k) < 1:
                raise ValueError(f"{k} must be a positive integer")
        for k in ("length", "height", "density", "young", "poisson", "speed", "dt"):
            x = getattr(self, k)
            if type(x) not in (int, float) or not isfinite(x):
                raise ValueError(f"Invalid {k}")
        if min(self.length, self.height, self.young, self.density, self.dt) <= 0:
            raise ValueError("Geometry, material scales and timestep must be positive")
        if not (-1 < self.poisson < 0.5):
            raise ValueError("Expected -1 < poisson < 0.5")
        if self.courant > 0.4:
            raise ValueError(f"Reduce dt, nominal wave Courant number {self.courant:.3g} > 0.4")

    @property
    def lame(self) -> tuple[float, float]:
        """Plane-strain Lamé constants (lambda, mu) in Pa."""
        nu = self.poisson
        mu = self.young / (2 * (1 + nu))
        return 2 * mu * nu / (1 - 2 * nu), mu

    @property
    def courant(self) -> float:
        lam, mu = self.lame
        h = min(self.length / self.nx, self.height / self.ny)
        return self.dt * sqrt((lam + 2 * mu) / self.density) / h
