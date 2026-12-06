"""
Run the experiment plan, one group at a time, within a time budget.

    python scripts/run_jobs.py --group A --root /content/drive/MyDrive/ovd \
        --data /content/data/shel5k --budget-min 170

- Finished jobs (``done/<id>.json`` under --root) are skipped, so the same command can
  be re-run after a Colab disconnect.
- A job is not started if its estimate exceeds the remaining budget; the command
  prints what is left so the next session can pick it up.
- A failing job is logged to ``logs/<id>.err`` and the runner moves on.
- ``--list`` prints the plan with estimates (after Run A, estimates use the measured
  seconds per training step from ``meta/calibration.json``).
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ovd.jobs import group_minutes, plan  # noqa: E402


def load_plan(root):
    calib = Path(root) / "meta" / "calibration.json"
    sec = json.loads(calib.read_text()) if calib.exists() else None
    return plan(sec), sec is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="persistent output folder (Google Drive)")
    ap.add_argument("--data", default="/content/data/shel5k", help="SHEL5K: images/ and annotations/")
    ap.add_argument("--work", default="/content/work", help="local scratch")
    ap.add_argument("--group", choices=list("ABCD"))
    ap.add_argument("--only", nargs="*", help="run only these job ids")
    ap.add_argument("--budget-min", type=float, default=170)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    jobs, calibrated = load_plan(args.root)
    done_dir = Path(args.root) / "done"
    done = {p.stem for p in done_dir.glob("*.json")} if done_dir.exists() else set()

    if args.list:
        print(f"estimates {'calibrated on this GPU' if calibrated else 'are pre-calibration guesses'}")
        for g, m in group_minutes([j for j in jobs if j.id not in done]).items():
            print(f"  group {g}: {m / 60:.1f} h remaining")
        for j in jobs:
            print(f"  [{'x' if j.id in done else ' '}] {j.group} {j.id:28s} ~{j.est_min:.0f} min")
        return

    from ovd.pipeline import KINDS, Paths, write_json

    paths = Paths(args.root, args.data, args.work)
    todo = [j for j in jobs if j.id not in done and (args.group is None or j.group == args.group)
            and (not args.only or j.id in args.only)]
    start = time.time()
    for j in todo:
        left = args.budget_min - (time.time() - start) / 60
        if j.est_min > left:
            print(f"stop: {j.id} needs ~{j.est_min:.0f} min, {left:.0f} min left in this session's budget")
            break
        print(f"\n=== {j.id} (~{j.est_min:.0f} min) ===", flush=True)
        t0 = time.time()
        try:
            summary = KINDS[j.kind](paths, **j.params)
            write_json(done_dir / f"{j.id}.json", {"minutes": (time.time() - t0) / 60, "summary": summary})
            print(f"done {j.id} in {(time.time() - t0) / 60:.1f} min: {summary}", flush=True)
        except Exception:  # keep going; the error is saved for the report
            err = traceback.format_exc()
            (paths.root / "logs" / f"{j.id}.err").write_text(err)
            print(f"FAILED {j.id}:\n{err}", flush=True)
            if j.kind == "prepare":
                raise
    jobs, _ = load_plan(args.root)
    done = {p.stem for p in done_dir.glob("*.json")}
    left = [j for j in jobs if j.id not in done and (args.group is None or j.group == args.group)]
    print(f"\n{len(left)} job(s) left in this group" + (": re-run this cell in a new session" if left else ""))


if __name__ == "__main__":
    main()
