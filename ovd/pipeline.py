"""
Implementations of the job kinds in ``ovd.jobs``. Each takes a ``Paths`` object and
the job params, writes its outputs under ``paths.root`` (Google Drive on Colab), and
returns a small summary dict for the done-marker.

Set ``OVD_SMOKE=1`` to shrink everything (tiny image size, 1 epoch, few bootstrap
resamples, few images): used by the end-to-end smoke test on synthetic data. Smoke
outputs are never valid results.
"""
import gzip
import json
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from ovd import TARGET_CLASSES, config
from ovd.data.shel5k import load_labels, to_gt_json
from ovd.data.splits import make_split, train_subset
from ovd.data.yolo_export import export
from ovd.jobs import SHIP_PREDICTIONS, run_id

SMOKE = os.environ.get("OVD_SMOKE") == "1"


def smoke(value, small):
    return small if SMOKE else value


@dataclass
class Paths:
    root: Path      # persistent outputs (Drive)
    data: Path      # SHEL5K on local disk: images/ + annotations/
    work: Path      # scratch on local disk (YOLO exports, short training runs)

    def __post_init__(self):
        self.root, self.data, self.work = Path(self.root), Path(self.data), Path(self.work)
        for sub in ("meta", "preds", "metrics", "runs", "latency", "failures", "done", "logs"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)

    @property
    def images(self):
        return self.data / "images"

    @property
    def annotations(self):
        return self.data / "annotations"


# --- small IO helpers -------------------------------------------------------------
def write_json(path, obj, gz=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(data)
    else:
        path.write_text(data, encoding="utf-8")


def read_json(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def _meta(paths, name):
    return read_json(paths.root / "meta" / name)


def _split_paths(paths, split):
    return [paths.images / n for n in _meta(paths, "split.json")[split]]


def _limit(names):
    return names[: smoke(len(names), 12)]


# --- jobs ---------------------------------------------------------------------------
def prepare(paths, **_):
    """Split, ground-truth JSON for val/test and the Round 1 sample, dataset stats."""
    records = load_labels(paths.annotations)
    on_disk = {p.name for p in paths.images.iterdir()}
    records = [r for r in records if r["name"] in on_disk]
    n_test, n_val = smoke(config_split()[0], 6), smoke(config_split()[1], 6)
    split = make_split([r["name"] for r in records], n_test=n_test, n_val=n_val)
    by_name = {r["name"]: r for r in records}
    write_json(paths.root / "meta" / "split.json", split)
    for s in ("val", "test"):
        write_json(paths.root / "meta" / f"gt_{s}.json", to_gt_json([by_name[n] for n in split[s]]))
    # Round 1 protocol, reproduced exactly: random.Random(0).sample over records in
    # sorted-XML order (legacy/phase2_round1/data.py: sample_pool).
    r1 = random.Random(0).sample(records, min(smoke(300, 8), len(records)))
    write_json(paths.root / "meta" / "gt_r1_sample.json", to_gt_json(r1))
    stats = dataset_stats(records, split)
    write_json(paths.root / "meta" / "stats.json", stats)
    return {"n_images": len(records), "split": {k: len(v) for k, v in split.items()}}


def config_split():
    from ovd.data.splits import N_TEST, N_VAL

    return N_TEST, N_VAL


def dataset_stats(records, split):
    import numpy as np

    from ovd.eval.compliance import violation_units
    from ovd.eval.errors import short_side

    by_name = {r["name"]: r for r in records}
    out = {}
    for s, names in split.items():
        recs = [by_name[n] for n in names]
        counts = {c: sum(1 for r in recs for cc, _ in r["boxes"] if cc == c) for c in TARGET_CLASSES}
        persons = [v for r in recs for _, v in r["persons"]]
        units = [u for r in recs for u in violation_units({"boxes": r["boxes"], "persons": r["persons"]})]
        heads = [short_side(b) for r in recs for c, b in r["boxes"] if c in ("hardhat", "no-hardhat")]
        out[s] = {
            "images": len(recs),
            "boxes": counts,
            "persons_with_helmet": sum(1 for v in persons if not v),
            "persons_without_helmet": sum(1 for v in persons if v),
            "violation_units": len(units),
            "orphan_bare_heads": sum(1 for k, _ in units if k == "head"),
            "images_with_violation": sum(1 for r in recs if violation_units({"boxes": r["boxes"], "persons": r["persons"]})),
            "head_short_side_px_percentiles": dict(zip(
                ["p10", "p25", "p50", "p75", "p90"],
                [float(x) for x in np.percentile(heads, [10, 25, 50, 75, 90])] if heads else [None] * 5)),
            "image_sizes": sorted({f"{r['width']}x{r['height']}" for r in recs})[:20],
        }
    return out


def _evaluate_and_save(paths, rid, preds_val, preds_test, extra, n_boot):
    from ovd.eval.run_eval import evaluate_run

    gt_val, gt_test = _meta(paths, "gt_val.json"), _meta(paths, "gt_test.json")
    gt_val = {k: gt_val[k] for k in preds_val}
    gt_test = {k: gt_test[k] for k in preds_test}
    metrics = evaluate_run(gt_val, preds_val, gt_test, preds_test, n_boot=n_boot)
    metrics.update({"run_id": rid, **extra})
    write_json(paths.root / "metrics" / f"{rid}.json", metrics)
    if rid in SHIP_PREDICTIONS:
        write_json(paths.root / "preds" / f"{rid}__val.json.gz", preds_val, gz=True)
        write_json(paths.root / "preds" / f"{rid}__test.json.gz", preds_test, gz=True)
    t = metrics["test"]
    return {"test_mAP50": t["detection"]["mAP50"], "test_mAP50_95": t["detection"]["mAP50_95"],
            "test_person_recall@recall90": t["at_threshold"]["recall90"]["person"]["recall"]}


def _predict_splits(paths, predict_fn):
    out, timing = {}, {}
    for s in ("val", "test"):
        imgs = _limit(_split_paths(paths, s))
        out[s], timing[s] = predict_fn(imgs)
    return out, timing


def zero_shot(paths, prompts, **_):
    from ovd.models.detectors import Detector

    det = Detector(config.YOLO_WORLD_WEIGHTS, "world", imgsz=smoke(config.IMGSZ, 160))
    det.set_prompts(config.PLAIN_PROMPTS if prompts == "plain" else config.ELABORATED_PROMPTS)
    preds, timing = _predict_splits(paths, det.predict)
    rid = f"zs_{prompts}"
    return _evaluate_and_save(paths, rid, preds["val"], preds["test"],
                              {"method": rid, "family": "zero_shot", "n_train": 0, "seed": None,
                               "predict_sec_per_image": timing}, smoke(config.N_BOOT, 20))


def legacy_r1(paths, **_):
    """Round 1 again (same 300 images, same prompts), scored by both evaluators."""
    from ovd.eval.detection import evaluate
    from ovd.eval.legacy_pooled import pooled_map50
    from ovd.models.detectors import Detector

    gt = _meta(paths, "gt_r1_sample.json")
    imgs = [paths.images / n for n in gt]
    det = Detector(config.YOLO_WORLD_WEIGHTS, "world", imgsz=smoke(config.IMGSZ, 160), half=False)
    out = {}
    for name, prompts in (("plain", config.PLAIN_PROMPTS), ("elaborated", config.ELABORATED_PROMPTS)):
        det.set_prompts(prompts)
        # one image per call, fp32: the way Round 1 predicted (batched letterboxing pads differently)
        preds = {p.name: det.predict_one(str(p)) for p in imgs}
        write_json(paths.root / "preds" / f"legacy_r1_{name}.json.gz", preds, gz=True)
        old, old_pc = pooled_map50(gt, preds, TARGET_CLASSES)
        new = evaluate(gt, preds, TARGET_CLASSES)
        new_all_point = evaluate(gt, preds, TARGET_CLASSES, interp="all_point")
        out[name] = {"legacy_pooled_map50": old, "legacy_pooled_per_class": old_pc,
                     "per_image_coco": new, "per_image_all_point_map50": new_all_point["mAP50"]}
    out["n_images"] = len(imgs)
    write_json(paths.root / "metrics" / "legacy_r1.json", out)
    return {k: v["legacy_pooled_map50"] for k, v in out.items() if isinstance(v, dict)}


def _yolo_dataset(paths, n, seed):
    split = _meta(paths, "split.json")
    names = train_subset(split["train"], n, seed)
    records = {r["name"]: r for r in load_labels(paths.annotations)}
    root = paths.work / "yolo" / f"n{'all' if n is None else n}_s{seed}"
    if root.exists():
        shutil.rmtree(root)
    return export(records, {"train": _limit(names) if SMOKE else names,
                            "val": _limit(split["val"])}, paths.images, root)


def _train(paths, kind, n, seed, epochs, project):
    from ultralytics import YOLO, YOLOWorld

    rid = run_id(kind, n, seed)
    run_dir = Path(project) / rid
    last = run_dir / "weights" / "last.pt"
    if last.exists() and (run_dir / "weights" / "TRAINING_DONE").exists():
        return last  # trained earlier; a later step (predict / eval) is what failed
    if last.exists():
        model = YOLOWorld(str(last)) if kind == "world" else YOLO(str(last))
        model.train(resume=True)
    else:
        data_yaml = _yolo_dataset(paths, n, seed)
        if kind == "world":
            model = YOLOWorld(config.YOLO_WORLD_WEIGHTS)
            model.set_classes(TARGET_CLASSES)
            extra = {"freeze": config.YOLO_WORLD_FREEZE}
        else:
            model = YOLO(config.YOLO_CLOSED_WEIGHTS)
            extra = {}
        model.train(data=str(data_yaml), epochs=epochs, imgsz=smoke(config.IMGSZ, 160),
                    batch=smoke(config.BATCH, 4), seed=seed, deterministic=True, val=False,
                    project=str(project), name=rid, exist_ok=True, workers=2, verbose=False,
                    plots=False, **extra)
    (run_dir / "weights" / "TRAINING_DONE").write_text("ok")
    return run_dir / "weights" / "last.pt"


def train_eval(paths, kind, n, seed, **_):
    from ovd.models.detectors import Detector

    rid = run_id(kind, n, seed)
    epochs = smoke(config.epochs_for(n), 1)
    # Long runs checkpoint straight to Drive so a disconnect can resume; short runs
    # train on local disk (writing last.pt to Drive every epoch would dominate their time).
    long_run = n is None or n >= 500
    project = paths.root / "runs" if long_run else paths.work / "runs"
    t0 = time.perf_counter()
    weights = _train(paths, kind, n, seed, epochs, project)
    train_min = (time.perf_counter() - t0) / 60
    # Weights of short runs stay on local disk (only the n >= 500 / full runs are needed
    # later, for latency and the demo); training curves and args always go to Drive.
    keep = paths.root / "runs" / rid
    keep.mkdir(parents=True, exist_ok=True)
    if weights.parent.parent != keep:
        for f in ("results.csv", "args.yaml"):
            if (weights.parent.parent / f).exists():
                shutil.copy2(weights.parent.parent / f, keep / f)
    det = Detector(str(weights), "world" if kind == "world" else "closed",
                   imgsz=smoke(config.IMGSZ, 160))
    preds, timing = _predict_splits(paths, det.predict)
    family = "finetune_yolo_world" if kind == "world" else "closed_yolo11"
    return _evaluate_and_save(paths, rid, preds["val"], preds["test"],
                              {"method": family, "family": family, "n_train": n or 3500, "seed": seed,
                               "epochs": epochs, "train_minutes": train_min,
                               "predict_sec_per_image": timing}, n_boot=0)


def calibrate(paths, **_):
    """One epoch per model on the full training split -> seconds per optimiser step."""
    import math

    from ultralytics import YOLO, YOLOWorld

    data_yaml = _yolo_dataset(paths, None, 0)
    n_train = len(list((data_yaml.parent / "train" / "images").iterdir()))
    out = {}
    for kind in ("world", "closed"):
        model = YOLOWorld(config.YOLO_WORLD_WEIGHTS) if kind == "world" else YOLO(config.YOLO_CLOSED_WEIGHTS)
        extra = {"freeze": config.YOLO_WORLD_FREEZE} if kind == "world" else {}
        if kind == "world":
            model.set_classes(TARGET_CLASSES)
        t0 = time.perf_counter()
        model.train(data=str(data_yaml), epochs=1, imgsz=smoke(config.IMGSZ, 160), batch=smoke(config.BATCH, 4),
                    val=False, project=str(paths.work / "calib"), name=kind, exist_ok=True,
                    workers=2, verbose=False, plots=False, **extra)
        sec = time.perf_counter() - t0
        iters = math.ceil(n_train / smoke(config.BATCH, 4))
        out[kind] = sec / iters
    write_json(paths.root / "meta" / "calibration.json", out)
    return out


def _gpu_name():
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _time_calls(fn, items, warmup=10):
    import statistics

    for x in items[:warmup]:
        fn(x)
    t = []
    for x in items:
        t0 = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - t0) * 1000)
    t.sort()
    return {"median_ms": statistics.median(t), "p90_ms": t[int(0.9 * (len(t) - 1))], "n": len(t)}


def latency(paths, method, **_):
    from ovd.models.detectors import Detector

    imgs = [str(p) for p in _split_paths(paths, "test")[: smoke(200, 6)]]
    res = {"device": _gpu_name(), "batch": 1, "imgsz": smoke(config.IMGSZ, 160), "images": len(imgs)}
    if method == "zero_shot":
        det = Detector(config.YOLO_WORLD_WEIGHTS, "world", imgsz=res["imgsz"])
        det.set_prompts(config.PLAIN_PROMPTS)
        res["zero_shot"] = _time_calls(det.predict_one, imgs)
    elif method == "trained":
        for rid, kind in (("ft_world_nall_s0", "world"), ("closed_yolo11_nall_s0", "closed")):
            w = paths.root / "runs" / rid / "weights" / "last.pt"
            if w.exists():
                res[rid] = _time_calls(Detector(str(w), kind, imgsz=res["imgsz"]).predict_one, imgs)
            else:
                res[rid] = "not trained yet"
    elif method == "two_stage":
        from ovd.models.two_stage import TwoStage
        from ovd.models.vlm_crop import CropClassifier

        ts = TwoStage(Detector(config.YOLO_WORLD_WEIGHTS, "world", imgsz=res["imgsz"]), CropClassifier())
        res["two_stage_end_to_end"] = _time_calls(lambda p: ts.run([p]), imgs)
        _, timing = ts.run(imgs)
        res["two_stage_breakdown"] = timing
    write_json(paths.root / "latency" / f"{method}.json", res)
    return {k: v for k, v in res.items() if isinstance(v, dict)}


def vlm_smoke(paths, **_):
    """A few real crops through the VLM before committing an hour to it: checks the
    model loads, the yes/no tokens resolve, and P(no) separates obvious cases."""
    from PIL import Image

    from ovd.models.two_stage import expand_box
    from ovd.models.vlm_crop import CropClassifier

    gt = _meta(paths, "gt_val.json")
    crops, labels = [], []
    for name, g in gt.items():
        img = None
        for cls, box in g["boxes"]:
            if cls in ("hardhat", "no-hardhat") and len([lab for lab in labels if lab == cls]) < 8:
                if img is None:
                    img = Image.open(paths.images / name).convert("RGB")
                crops.append(img.crop(tuple(expand_box(box, config.CROP_MARGIN, *img.size))))
                labels.append(cls)
        if len(labels) >= 16:
            break
    clf = CropClassifier()
    p = clf.p_no_helmet(crops)
    rows = [{"label": lab, "p_no_helmet": round(x, 3)} for lab, x in zip(labels, p)]
    mean = {c: sum(r["p_no_helmet"] for r in rows if r["label"] == c) / max(1, sum(r["label"] == c for r in rows))
            for c in ("hardhat", "no-hardhat")}
    out = {"rows": rows, "mean_p_no_helmet": mean, "yes_ids": clf.yes_ids, "no_ids": clf.no_ids,
           "fp16_fell_back_to_fp32": clf.fell_back_to_fp32, "device": clf.device}
    write_json(paths.root / "meta" / "vlm_smoke.json", out)
    return {"mean_p_no_helmet": mean}


def two_stage(paths, **_):
    from ovd.models.detectors import Detector
    from ovd.models.two_stage import TwoStage
    from ovd.models.vlm_crop import CropClassifier

    ts = TwoStage(Detector(config.YOLO_WORLD_WEIGHTS, "world", imgsz=smoke(config.IMGSZ, 160)), CropClassifier())
    preds, timing = _predict_splits(paths, lambda imgs: ts.run([str(p) for p in imgs]))
    return _evaluate_and_save(paths, "two_stage_vlm", preds["val"], preds["test"],
                              {"method": "two_stage_vlm", "family": "zero_shot", "n_train": 0, "seed": None,
                               "timing": timing}, smoke(config.N_BOOT, 20))


def failures(paths, **_):
    """Crops of missed violations and false alarms on test, at each method's val-chosen
    recall-90 threshold, plus appearance attributes. For the author's review only:
    not committed while the dataset licence is unconfirmed."""
    from PIL import Image

    import numpy as np

    from ovd.eval.compliance import ComplianceEval
    from ovd.eval.errors import brightness, dominant_colour

    gt = _meta(paths, "gt_test.json")
    summary = {}
    for rid in sorted(SHIP_PREDICTIONS):
        pfile = paths.root / "preds" / f"{rid}__test.json.gz"
        mfile = paths.root / "metrics" / f"{rid}.json"
        if not (pfile.exists() and mfile.exists()):
            summary[rid] = "missing predictions"
            continue
        preds = read_json(pfile)
        thr = read_json(mfile)["thresholds"]["recall90"]
        comp = ComplianceEval({k: gt[k] for k in preds}, preds)
        out_dir = paths.root / "failures" / rid
        rows = []
        cases = [("missed", n, b, None) for n, _, b in comp.missed_units(thr)] + \
                [("false_alarm", n, b, s) for n, s, b in comp.false_alarms(thr)]
        random.Random(0).shuffle(cases)
        for i, (kind, name, box, score) in enumerate(cases):
            img = Image.open(paths.images / name).convert("RGB")
            crop = img.crop(tuple(int(v) for v in box))
            arr = np.asarray(crop)
            hat = None
            if kind == "false_alarm":  # what hat was the wearer actually wearing?
                hats = [b for c, b in gt[name]["boxes"] if c == "hardhat"
                        and box[0] <= (b[0] + b[2]) / 2 <= box[2] and box[1] <= (b[1] + b[3]) / 2 <= box[3]]
                if hats:
                    hat = dominant_colour(np.asarray(img.crop(tuple(int(v) for v in hats[0]))))
            row = {"kind": kind, "image": name, "box": box, "score": score,
                   "short_side_px": float(min(box[2] - box[0], box[3] - box[1])),
                   "brightness": brightness(arr) if arr.size else None, "hat_colour_under_alert": hat}
            rows.append(row)
            if sum(r["kind"] == kind for r in rows) <= 40:  # save at most 40 crops per kind
                d = out_dir / kind
                d.mkdir(parents=True, exist_ok=True)
                from ovd.models.two_stage import expand_box

                ctx = img.crop(tuple(expand_box(box, 0.6, *img.size)))
                ctx.save(d / f"{i:04d}_{Path(name).stem}.jpg", quality=90)
        write_json(out_dir / "cases.json", {"threshold": thr, "rows": rows})
        summary[rid] = {"missed": sum(r["kind"] == "missed" for r in rows),
                        "false_alarm": sum(r["kind"] == "false_alarm" for r in rows)}
    return summary


KINDS = {"prepare": prepare, "zero_shot": zero_shot, "legacy_r1": legacy_r1, "calibrate": calibrate,
         "latency": latency, "train_eval": train_eval, "vlm_smoke": vlm_smoke, "two_stage": two_stage,
         "failures": failures}
