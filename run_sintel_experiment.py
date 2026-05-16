#!/usr/bin/env python3
"""
Launch training on MPI Sintel Final with ClifFlowNetSS1 + helicity input.

Examples (from project root):
  # Baseline: Cl(2,0)-style signature [1,1], all blades meaningful (helicity on blade 3)
  python run_sintel_experiment.py --name helicity_baseline --g 1 1

  # Cl(0,2): both basis vectors square to -1 (Euclidean plane with negative-definite metric)
  python run_sintel_experiment.py --name helicity_cl02 --g -1 -1

  # Ablate non-scalar blades with normalized random noise (training + val use same flag)
  python run_sintel_experiment.py --name rand_blade1 --g 1 1 --random-blade 1
  python run_sintel_experiment.py --name rand_blades_12 --g 1 1 --random-blades 1 2
  python run_sintel_experiment.py --name rand_blades_123 --g 1 1 --random-blades 1 2 3

After training, copy the best checkpoint from the timestamped folder under sintel_final/
to models_checkpoints/model_best_sintel_final_flownetss1_clifford_<name>.pth.tar for the eval notebook.
"""
import argparse
import importlib
import runpy
import sys


def main():
    p = argparse.ArgumentParser(description="Train ClifFlowNetSS1 on Sintel Final with experiment flags.")
    p.add_argument("--name", type=str, default="run", help="Tag for logging / checkpoint naming hint.")
    p.add_argument("--g", nargs=2, type=float, default=[1.0, 1.0], help="Clifford signature (e.g. 1 1 for Cl(2,0), -1 -1 for Cl(0,2)).")
    p.add_argument(
        "--random-blade",
        type=int,
        default=None,
        choices=[1, 2, 3],
        help="Single blade to randomize (deprecated if --random-blades is set).",
    )
    p.add_argument(
        "--random-blades",
        nargs="*",
        type=int,
        default=None,
        help="One or more blades in {1,2,3} to randomize, e.g. --random-blades 1 2",
    )
    args = p.parse_args()

    import config

    config.DATASET = "sintel_final"
    config.ADD_BLADES = True
    config.ARCHITECTURE = "flownetss1_clifford"
    config.USE_HELICITY = True
    config.USE_LAPLACIAN = False
    config.LAST_BLADE_ZEROS = False
    config.MULT_HELICITY = False
    config.g = [args.g[0], args.g[1]]
    if args.random_blades is not None and len(args.random_blades) > 0:
        config.RANDOM_BLADES = list(args.random_blades)
        config.RANDOM_BLADE = None
    elif args.random_blade is not None:
        config.RANDOM_BLADES = [args.random_blade]
        config.RANDOM_BLADE = None
    else:
        config.RANDOM_BLADES = None
        config.RANDOM_BLADE = None
    config.evaluate = False

    importlib.reload(config)

    print("=" * 60)
    print("Experiment:", args.name)
    print("  g =", config.g, "  RANDOM_BLADES =", getattr(config, "RANDOM_BLADES", None))
    print("  (helicity baseline: blade 3 = helicity when no random_blades)")
    print("=" * 60)

    sys.argv[0] = "main.py"
    runpy.run_path("main.py", run_name="__main__")


if __name__ == "__main__":
    main()
