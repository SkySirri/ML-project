"""Run nn/train.py on M1, V1 and V2, keeping each run's outputs in its own folder."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "nn" / "train.py"
OUT = ROOT / "experiments"


def main():
    if "test_predictions.csv" not in TRAIN.read_text():
        sys.exit("nn/train.py does not save test_predictions.csv yet; add that first")
    for name in ["m1", "v1", "v2"]:
        csv = OUT / f"{name}.csv"
        if not csv.exists():
            sys.exit(f"Missing {csv}; run prepare_experiments.py first")
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        predictions = folder / "test_predictions.csv"
        predictions.unlink(missing_ok=True)  # never analyze output from an older run

        print(f"=== {name} ===", flush=True)
        run = subprocess.run([sys.executable, str(TRAIN), "--csv", str(csv)],
                             cwd=folder, capture_output=True, text=True)
        (folder / "log.txt").write_text(run.stdout + run.stderr)
        print(run.stdout + run.stderr)
        if run.returncode != 0:
            sys.exit(f"{name} failed; see {folder / 'log.txt'}")
        if not predictions.exists():
            sys.exit(f"{name} finished without writing {predictions}")


if __name__ == "__main__":
    main()
