"""
Every experimental setting in one place, so the README, the notebook and the scripts
cannot drift apart. Changing a value here changes the experiment: record why in the PR.
"""
import math

# --- models -------------------------------------------------------------------------
YOLO_WORLD_WEIGHTS = "yolov8s-worldv2.pt"   # open-vocabulary detector (CLIP text encoder)
YOLO_CLOSED_WEIGHTS = "yolo11s.pt"          # closed-set baseline, COCO-pretrained, similar size
VLM_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"  # fits a free-tier T4 in fp16

# SHEL5K images are ~416 px; 640 upsamples them, which helps the many small heads.
# The same size is used for every method, for training and for inference.
IMGSZ = 640

# Evaluation threshold (COCO / YOLO-val convention): keep almost everything and let the
# score ranking decide mAP. Display thresholds are separate and never affect metrics.
EVAL_CONF = 0.001
MAX_DET = 300

# --- prompts ------------------------------------------------------------------------
PLAIN_PROMPTS = {"person": "person", "hardhat": "hardhat", "no-hardhat": "no-hardhat"}
# Verbatim from Phase 2 Round 1 (docs/superpowers/specs/2026-07-19-...-pivot-design.md)
ELABORATED_PROMPTS = {
    "person": "person, construction worker",
    "hardhat": "hardhat, safety helmet worn correctly on head",
    "no-hardhat": "bare head, no safety helmet, hard hat violation",
}

# --- VLM two-stage ------------------------------------------------------------------
TWO_STAGE_PROMPTS = {"person": "person", "head": "head"}
HEAD_MIN_SCORE = 0.01      # candidate heads below this are not sent to the VLM
HEAD_MAX_PER_IMAGE = 50    # caps VLM calls per image (SHEL5K averages ~4.4 labelled heads)
CROP_MARGIN = 0.25         # expand the head box by 25% per side so the hat brim stays in view
VLM_QUESTION = "Is this person wearing a hard hat or safety helmet? Answer with yes or no."

# --- training -----------------------------------------------------------------------
SEEDS = (0, 1, 2)
DATA_EFFICIENCY_N = (10, 50, 100, 500, None)  # None = the whole training split (3,500)
BATCH = 16
YOLO_WORLD_FREEZE = 10  # freeze the vision backbone, as in Phase 1 (neck + head trained)


def epochs_for(n_train, n_full=3500):
    """Fixed schedule, no early stopping (the last checkpoint is evaluated).

    Small sets get more epochs so every run sees a comparable number of optimiser
    steps, capped at 300; the full set gets 30. Using val for early stopping would
    quietly spend 500 extra labels on the N=10 run and distort the data-efficiency
    question, so val is only used to choose alert thresholds.
    """
    n = n_full if n_train is None else n_train
    return int(min(300, max(30, math.ceil(15000 / n))))


# --- business metric ----------------------------------------------------------------
TARGET_RECALL = 0.90
THRESHOLD_GRID = [0.001, 0.002, 0.005] + [round(0.01 * i, 2) for i in range(1, 100)]
N_BOOT = 1000
