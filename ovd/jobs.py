"""
The full experiment plan as a list of jobs (pure data, unit-tested).

Groups follow the Colab execution order; each group is meant to fit one free-tier
session (under ~3 h) and every job leaves a ``done/<id>.json`` marker on Google
Drive, so re-running a cell after a disconnect skips finished work.
"""
import math
from dataclasses import dataclass, field

from ovd.config import BATCH, DATA_EFFICIENCY_N, SEEDS, epochs_for

N_TRAIN_FULL = 3500

# Seconds per optimiser step (batch 16, 640 px, T4, AMP) used until Run A measures
# the real value (calibration.json). Deliberately pessimistic guesses.
DEFAULT_SEC_PER_ITER = {"world": 0.40, "closed": 0.30}

# Runs whose test/val predictions are shipped in the results zip for offline analysis
# (paired bootstrap, error analysis). Others ship metrics only, to keep the zip small.
SHIP_PREDICTIONS = {"zs_plain", "zs_elaborated", "two_stage_vlm",
                    "ft_world_nall_s0", "closed_yolo11_nall_s0"}


@dataclass
class Job:
    id: str
    group: str
    kind: str
    params: dict = field(default_factory=dict)
    est_min: float = 5.0


def run_id(kind, n, seed):
    prefix = "ft_world" if kind == "world" else "closed_yolo11"
    return f"{prefix}_n{'all' if n is None else n}_s{seed}"


def train_minutes(kind, n, sec_per_iter=None):
    s = (sec_per_iter or DEFAULT_SEC_PER_ITER)[kind]
    n_img = N_TRAIN_FULL if n is None else n
    iters = epochs_for(n) * math.ceil(n_img / BATCH)
    return iters * s / 60 * 1.15 + 3  # +15% overhead, +3 min predict/eval on val+test


def plan(sec_per_iter=None):
    jobs = [
        Job("prepare", "A", "prepare", est_min=3),
        Job("zs_plain", "A", "zero_shot", {"prompts": "plain"}, 6),
        Job("zs_elaborated", "A", "zero_shot", {"prompts": "elaborated"}, 6),
        Job("legacy_r1", "A", "legacy_r1", est_min=4),
        Job("calibrate", "A", "calibrate", est_min=20),
        Job("latency_zero_shot", "A", "latency", {"method": "zero_shot"}, 3),
    ]
    for seed in SEEDS:
        for kind in ("world", "closed"):
            jobs.append(Job(run_id(kind, None, seed), "B", "train_eval",
                            {"kind": kind, "n": None, "seed": seed},
                            round(train_minutes(kind, None, sec_per_iter), 1)))
    for seed in SEEDS:
        for n in [x for x in DATA_EFFICIENCY_N if x is not None]:
            for kind in ("world", "closed"):
                jobs.append(Job(run_id(kind, n, seed), "C", "train_eval",
                                {"kind": kind, "n": n, "seed": seed},
                                round(train_minutes(kind, n, sec_per_iter), 1)))
    jobs += [
        Job("vlm_smoke", "D", "vlm_smoke", est_min=8),
        Job("two_stage_vlm", "D", "two_stage", est_min=60),
        Job("latency_two_stage", "D", "latency", {"method": "two_stage"}, 8),
        Job("latency_trained", "D", "latency", {"method": "trained"}, 4),
        Job("failures", "D", "failures", est_min=10),
    ]
    return jobs


def group_minutes(jobs):
    out = {}
    for j in jobs:
        out[j.group] = out.get(j.group, 0) + j.est_min
    return out
