"""Run from the repository root or give explicit configuration paths."""
import argparse
import json
from pathlib import Path

import warp as wp

from .config import Beam
from .gradient import check_gradient
from .simulation import simulate
from .solver import ASSEMBLIES


def main():
    parser = argparse.ArgumentParser(description="Simulate a plane-strain cantilever or check its displacement gradient.")
    parser.add_argument("action", choices=["run", "gradcheck"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--assembly", choices=ASSEMBLIES, default="generic",
                        help="Warp FEM generic/dispatch or specialized rectangular q1")
    parser.add_argument("--graph", action="store_true", help="CUDA Graph replay for forward runs")
    parser.add_argument("--out", type=Path, help="new directory for a forward trajectory")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    if args.action == "gradcheck":
        if args.out or args.graph:
            parser.error("--out and --graph are only for run")
        case = Beam.load(args.config or "configs/probe.toml")
        result = check_gradient(case, args.device, assembly=args.assembly)
        print(json.dumps(result, indent=2, allow_nan=False))
        if result["relative_error"] > 1e-5:
            raise SystemExit("Gradient mismatch")
    else:
        if args.out and args.out.exists():
            parser.error("Output exists. Choose a fresh --out directory.")
        case = Beam.load(args.config or "configs/beam.toml")
        traj = simulate(case, args.device, assembly=args.assembly, graph=args.graph)
        if args.out:
            traj.save(args.out)
        print(json.dumps(traj.metadata, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
