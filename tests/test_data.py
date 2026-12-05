from conftest import FIXTURES

from ovd.data.shel5k import load_labels, parse_voc, to_gt_json
from ovd.data.splits import make_split, train_subset
from ovd.data.yolo_export import data_yaml_text, export, to_yolo_lines


def test_parse_voc_remaps_and_keeps_person_status():
    rec = parse_voc(FIXTURES / "hard_hat_workers_fixture.xml")
    assert rec["name"] == "hard_hat_workers_fixture.png"
    assert (rec["width"], rec["height"]) == (415, 416)
    classes = sorted(c for c, _ in rec["boxes"])
    # helmet, face and the stray native "person" are dropped
    assert classes == ["hardhat", "no-hardhat", "person", "person"]
    assert sorted(v for _, v in rec["persons"]) == [False, True]
    violator = [b for b, v in rec["persons"] if v][0]
    assert violator == [20.0, 50.0, 110.0, 400.0]


def test_load_labels_and_gt_json(tmp_path):
    (tmp_path / "a.xml").write_text((FIXTURES / "hard_hat_workers_fixture.xml").read_text())
    recs = load_labels(tmp_path)
    gt = to_gt_json(recs)
    assert list(gt) == ["hard_hat_workers_fixture.png"]
    assert len(gt["hard_hat_workers_fixture.png"]["persons"]) == 2


NAMES = [f"hard_hat_workers{i}.png" for i in range(5000)]


def test_split_sizes_disjoint_and_order_independent():
    s = make_split(NAMES)
    assert (len(s["test"]), len(s["val"]), len(s["train"])) == (1000, 500, 3500)
    assert not set(s["test"]) & set(s["val"])
    assert not set(s["test"]) & set(s["train"])
    assert not set(s["val"]) & set(s["train"])
    assert make_split(list(reversed(NAMES))) == s


def test_train_subsets_are_nested_and_seed_dependent():
    train = make_split(NAMES)["train"]
    prev = set()
    for n in (10, 50, 100, 500):
        cur = set(train_subset(train, n, seed=0))
        assert len(cur) == n and prev <= cur
        prev = cur
    assert set(train_subset(train, None, seed=0)) == set(train)
    assert train_subset(train, 10, seed=0) != train_subset(train, 10, seed=1)
    assert train_subset(train, 10, seed=2) == train_subset(list(reversed(train)), 10, seed=2)


def test_yolo_lines_normalise_per_image_size_and_clip():
    rec = {"width": 400, "height": 200, "boxes": [
        ("hardhat", [100, 50, 200, 150]),
        ("person", [-10, 0, 50, 250]),     # clipped
        ("no-hardhat", [10, 10, 10, 30]),  # zero width -> dropped
    ]}
    lines = to_yolo_lines(rec)
    assert lines[0] == "1 0.375000 0.500000 0.250000 0.500000"
    assert lines[1] == "0 0.062500 0.500000 0.125000 1.000000"
    assert len(lines) == 2


def test_export_writes_layout(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (img_dir / "a.png").write_bytes(b"x")
    recs = {"a.png": {"width": 10, "height": 10, "boxes": [("person", [0, 0, 5, 5])]}}
    yaml_path = export(recs, {"train": ["a.png"], "val": ["a.png"]}, img_dir, tmp_path / "out")
    assert (tmp_path / "out/train/labels/a.txt").read_text() == "0 0.250000 0.250000 0.500000 0.500000"
    assert (tmp_path / "out/val/images/a.png").is_symlink()
    assert "2: no-hardhat" in yaml_path.read_text()
    assert data_yaml_text("/r").startswith("path: /r")
