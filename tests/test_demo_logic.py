from PIL import Image

from ovd.demo_logic import draw, summary_rows, verdicts

P1 = [0, 0, 100, 200]
P2 = [200, 0, 300, 200]


def test_head_assigned_to_person_and_threshold():
    dets = [["person", 0.9, P1], ["person", 0.8, P2],
            ["no-hardhat", 0.6, [30, 5, 60, 35]],      # inside P1
            ["hardhat", 0.9, [230, 5, 260, 35]],       # P2 wears one
            ["no-hardhat", 0.1, [240, 5, 270, 35]]]    # below threshold
    persons, loose = verdicts(dets, threshold=0.25)
    assert [p["status"] for p in persons] == ["violation", "ok"]
    assert persons[0]["head_score"] == 0.6 and persons[1]["head_score"] is None
    assert loose == []


def test_low_person_score_and_loose_head():
    dets = [["person", 0.1, P1], ["no-hardhat", 0.5, [30, 5, 60, 35]]]
    persons, loose = verdicts(dets, threshold=0.25)
    assert persons == [] and len(loose) == 1


def test_nested_people_pick_smallest_box():
    big, small = [0, 0, 400, 400], [10, 10, 110, 210]
    persons, _ = verdicts([["person", 0.9, big], ["person", 0.9, small],
                           ["no-hardhat", 0.7, [40, 20, 70, 50]]], 0.25)
    assert [p["violation"] for p in persons] == [False, True]


def test_rows_and_draw():
    persons, loose = verdicts([["person", 0.9, P1], ["no-hardhat", 0.5, [150, 5, 180, 35]]], 0.25)
    rows = summary_rows(persons, loose)
    assert rows[0][1].startswith("未偵測到頭部") and rows[1][1].startswith("沒戴")
    img = draw(Image.new("RGB", (320, 240)), persons, loose, extra=[["ladder", 0.4, [5, 5, 50, 50]]])
    assert img.size == (320, 240) and img.getpixel((0, 100)) != (0, 0, 0)


def test_violation_wins_over_hardhat_in_same_person():
    persons, _ = verdicts([["person", 0.9, P1], ["hardhat", 0.8, [30, 5, 60, 35]],
                           ["no-hardhat", 0.5, [32, 6, 62, 36]]], 0.25)
    assert persons[0]["status"] == "violation"
