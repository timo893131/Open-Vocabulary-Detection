"""Open-vocabulary detection for hard-hat compliance (Phase 2).

Pure-logic modules (``ovd.data``, ``ovd.eval``) import only the standard library and
numpy, so the test suite and CI run without torch, ultralytics or transformers.
Model wrappers in ``ovd.models`` import those heavy dependencies lazily.
"""

TARGET_CLASSES = ["person", "hardhat", "no-hardhat"]
