"""
Push one Phase 2 stage to Kaggle as a private GPU notebook (script kernel) and start it.

    python scripts/kaggle_push.py --user <kaggle user> --stage a [--commit <sha>] [--dry-run]

Stages (each one Kaggle session, at most 12 h; later stages read earlier outputs):

    a: group A (split, zero-shot, Round 1 rerun, calibration)   no inputs
    b: group B (full training, 3 seeds x 2 models)               input: a
    c: group C (data-efficiency curve)                           input: a
    d: group D (VLM two-stage, latency, failure cases)           inputs: a, b

b and c can run at the same time. Re-pushing a stage starts it again; jobs already
finished in its inputs are skipped. Needs the Kaggle CLI (`pip install kaggle`) and
a Kaggle API token; the dataset is downloaded inside the session, never uploaded.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
STAGES = {
    "a": {"groups": ["A"], "inputs": []},
    "b": {"groups": ["B"], "inputs": ["a"]},
    "c": {"groups": ["C"], "inputs": ["a"]},
    "d": {"groups": ["D"], "inputs": ["a", "b"]},
}
BUDGET_MIN = 650   # leaves ~1 h of the 12 h session for setup and packaging


def slug(user, stage):
    return f"{user}/ovd-phase2-{stage}"


def build(user, stage, commit, out_dir):
    spec = STAGES[stage]
    code = (HERE / "kaggle" / "runner_template.py").read_text().format(
        stage=stage, groups=spec["groups"], commit=commit, budget_min=BUDGET_MIN)
    (out_dir / "runner.py").write_text(code)
    meta = {
        "id": slug(user, stage),
        "title": f"ovd-phase2-{stage}",
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [slug(user, s) for s in spec["inputs"]],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--stage", choices=sorted(STAGES), required=True)
    ap.add_argument("--commit", help="git commit to run (default: HEAD, must be pushed)")
    ap.add_argument("--kaggle", default="kaggle", help="Kaggle CLI command")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    commit = args.commit or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    with tempfile.TemporaryDirectory() as d:
        meta = build(args.user, args.stage, commit, Path(d))
        print(json.dumps(meta, indent=1))
        if not args.dry_run:
            subprocess.run(args.kaggle.split() + ["kernels", "push", "-p", d], check=True)


if __name__ == "__main__":
    sys.exit(main())
