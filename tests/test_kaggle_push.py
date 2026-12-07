import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("kaggle_push", ROOT / "scripts" / "kaggle_push.py")
kp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kp)


def test_every_stage_renders_valid_python_and_metadata(tmp_path):
    for stage, s in kp.STAGES.items():
        d = tmp_path / stage
        d.mkdir()
        meta = kp.build("someone", stage, "abc123", d)
        code = (d / "runner.py").read_text()
        ast.parse(code)
        assert f'STAGE = "{stage}"' in code and 'COMMIT = "abc123"' in code
        assert f"GROUPS = {s['groups']!r}" in code
        assert json.loads((d / "kernel-metadata.json").read_text()) == meta
        assert meta["is_private"] and meta["enable_gpu"] and meta["code_file"] == "runner.py"
        assert meta["kernel_sources"] == [f"someone/ovd-phase2-{x}" for x in s["inputs"]]


def test_stage_inputs_come_before_the_stage():
    order = sorted(kp.STAGES)
    for stage, s in kp.STAGES.items():
        assert all(order.index(i) < order.index(stage) for i in s["inputs"])
