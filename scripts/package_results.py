"""
Zip everything the report needs from the Drive output folder: metrics, meta (split,
labels for val/test, stats, calibration), shipped predictions, latency, training
curves, failure crops and done-markers. Model weights are left out.

    python scripts/package_results.py --root /content/drive/MyDrive/ovd --out /content/ovd_results.zip
"""
import argparse
import zipfile
from pathlib import Path

INCLUDE = ("meta", "metrics", "preds", "latency", "failures", "done", "logs")
EXCLUDE_SUFFIX = (".pt", ".safetensors", ".part")


def collect(root):
    root = Path(root)
    files = []
    for sub in INCLUDE:
        files += [p for p in (root / sub).rglob("*") if p.is_file()]
    files += [p for p in (root / "runs").rglob("results.csv")]
    files += [p for p in (root / "runs").rglob("args.yaml")]
    return sorted(p for p in files if not p.name.endswith(EXCLUDE_SUFFIX))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = collect(args.root)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path("ovd_results") / p.relative_to(args.root))
    size = Path(args.out).stat().st_size / 1e6
    print(f"{len(files)} files -> {args.out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
