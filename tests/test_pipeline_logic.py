import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from ovd.config import epochs_for  # noqa: E402
from ovd.eval.errors import brightness, dominant_colour, recall_by_attribute, size_bucket  # noqa: E402
from ovd.eval.compliance import ComplianceEval  # noqa: E402
from ovd.eval.run_eval import evaluate_run  # noqa: E402
from ovd.jobs import group_minutes, plan, run_id, train_minutes  # noqa: E402
from ovd.models.two_stage import combine, expand_box, select_heads, yes_no_probability  # noqa: E402


def test_expand_box_clips_to_image():
    assert expand_box([10, 10, 30, 50], 0.25, 100, 100) == [5.0, 0.0, 35.0, 60.0]
    assert expand_box([90, 90, 100, 100], 0.5, 100, 100) == [85.0, 85.0, 100.0, 100.0]


def test_two_stage_combine_scores():
    dets = [["person", 0.9, [0, 0, 50, 100]], ["head", 0.8, [10, 0, 30, 20]],
            ["head", 0.005, [60, 0, 70, 10]]]  # below HEAD_MIN_SCORE -> not sent to the VLM
    assert len(select_heads(dets)) == 1
    out = combine(dets, [0.25])
    assert out[0] == ["person", 0.9, [0, 0, 50, 100]]
    assert out[1] == ["hardhat", pytest.approx(0.6), [10, 0, 30, 20]]
    assert out[2] == ["no-hardhat", pytest.approx(0.2), [10, 0, 30, 20]]
    with pytest.raises(ValueError):
        combine(dets, [])


def test_yes_no_probability():
    assert yes_no_probability(0.0, 0.0) == pytest.approx(0.5)
    assert yes_no_probability(10.0, 0.0) < 1e-4
    assert yes_no_probability(-1000.0, 1000.0) == pytest.approx(1.0)  # no overflow


def test_epoch_schedule():
    assert [epochs_for(n) for n in (10, 50, 100, 500, None)] == [300, 300, 150, 30, 30]


def test_plan_ids_unique_and_groups():
    jobs = plan()
    ids = [j.id for j in jobs]
    assert len(ids) == len(set(ids))
    assert run_id("world", None, 0) == "ft_world_nall_s0" and run_id("closed", 10, 2) == "closed_yolo11_n10_s2"
    assert sum(j.kind == "train_eval" for j in jobs) == 2 * 3 * 5  # 2 models x 3 seeds x 5 sizes
    assert set(group_minutes(jobs)) == {"A", "B", "C", "D"}
    assert train_minutes("world", None, {"world": 0.1, "closed": 0.1}) < train_minutes("world", None)


def test_errors_helpers():
    assert size_bucket(8) == "<16px" and size_bucket(20) == "16–32px" and size_bucket(40) == "≥32px"
    yellow = np.zeros((10, 10, 3), np.uint8)
    yellow[...] = (240, 200, 20)
    assert dominant_colour(yellow) == "yellow"
    white = np.full((10, 10, 3), 245, np.uint8)
    assert dominant_colour(white) == "white"
    blue = np.zeros((10, 10, 3), np.uint8)
    blue[...] = (20, 60, 220)
    assert dominant_colour(blue) == "blue"
    assert brightness(white) == pytest.approx(245, abs=0.5)


def _gt(n=8):
    gts = {}
    for i in range(n):
        gts[f"i{i}"] = {"boxes": [["person", [0, 0, 100, 300]], ["no-hardhat", [30, 10, 60, 40]],
                                  ["person", [200, 0, 300, 300]], ["hardhat", [230, 10, 270, 50]]],
                        "persons": [[[0, 0, 100, 300], True], [[200, 0, 300, 300], False]]}
    return gts


def test_recall_by_attribute_and_evaluate_run():
    gts = _gt()
    preds = {k: [["no-hardhat", 0.9 if i % 2 else 0.2, [31, 11, 59, 39]], ["person", 0.8, [0, 0, 100, 300]]]
             for i, k in enumerate(gts)}
    comp = ComplianceEval(gts, preds)
    r = recall_by_attribute(comp.units, gts, 0.5)
    assert r["size"]["16–32px"] == {"n": 8, "caught": 4, "recall": 0.5}
    m = evaluate_run(gts, preds, gts, preds, n_boot=10)
    assert m["thresholds"]["recall90"] == 0.2 and m["thresholds"]["recall90_reached_on_val"]
    assert m["test"]["at_threshold"]["recall90"]["person"]["recall"] == 1.0
    assert set(m["test_ci"]) >= {"mAP50", "mAP50_95", "person_recall@recall90"}
    json.dumps(m)


def test_download_helpers(tmp_path):
    import download_shel5k as d

    pages = {0: [{"filename": f"a{i}.png", "size": 3, "content_details": {"download_url": f"u{i}"}} for i in range(2)],
             2: [{"filename": "a0.xml", "content_details": {"size": 3, "download_url": "x"}}]}

    def fetch(url, timeout=60):
        if "$start=" in url:
            start = int(url.split("$start=")[1])
            return json.dumps(pages.get(start, [])).encode()
        return b"abc"

    files = d.list_files(fetch, page=2)
    assert [d.entry_info(f)[0] for f in files] == ["a0.png", "a1.png", "a0.xml"]
    assert d.download_one(files[0], tmp_path, fetch) == "downloaded"
    assert d.download_one(files[0], tmp_path, fetch) == "exists"
    assert d.download_one(files[2], tmp_path, fetch) == "downloaded"
    assert (tmp_path / "images/a0.png").read_bytes() == b"abc"
    assert (tmp_path / "annotations/a0.xml").exists()
    assert d.target_path(tmp_path, "readme.txt") is None


def test_two_stage_run_with_fake_models(tmp_path):
    """Exercises TwoStage.run end to end (crop -> classifier -> combine) without any model."""
    pytest.importorskip("PIL")
    from PIL import Image

    from ovd.models.two_stage import TwoStage

    path = tmp_path / "a.png"
    Image.new("RGB", (200, 100), (128, 128, 128)).save(path)

    class FakeDetector:
        def set_prompts(self, prompts):
            assert set(prompts) == {"person", "head"}

        def predict(self, paths, batch=16):
            return {"a.png": [["person", 0.9, [0, 0, 100, 100]], ["head", 0.8, [20, 0, 60, 30]],
                              ["head", 0.4, [120, 0, 160, 30]]]}, 0.01

    class FakeClassifier:
        seen = []

        def p_no_helmet(self, crops):
            self.seen.extend(c.size for c in crops)
            return [0.1, 0.7]

    clf = FakeClassifier()
    out, timing = TwoStage(FakeDetector(), clf).run([str(path)])
    assert clf.seen == [(60, 38), (60, 38)]  # 40x30 heads +25% per side; top clipped at 0 -> 0..37.5
    dets = out["a.png"]
    assert dets[0][0] == "person"
    assert dets[1:] == [["hardhat", pytest.approx(0.72), [20, 0, 60, 30]], ["no-hardhat", pytest.approx(0.08), [20, 0, 60, 30]],
                        ["hardhat", pytest.approx(0.12), [120, 0, 160, 30]], ["no-hardhat", pytest.approx(0.28), [120, 0, 160, 30]]]
    assert timing["heads_per_image"] == 2
