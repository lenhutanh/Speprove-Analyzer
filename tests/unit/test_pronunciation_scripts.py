import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_script(name: str) -> Any:
    script_path = _ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_script_helpers(tmp_path: Path) -> None:
    mod = _load_script("export_pronunciation_onnx.py")
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"hello-onnx")
    lock_path = mod.write_sha256_file(artifact)
    assert lock_path.is_file()
    assert mod.compute_sha256(artifact) in lock_path.read_text(encoding="utf-8")
    a = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    assert mod.cosine_similarity(a, a) > 0.9999


def test_benchmark_script_helpers() -> None:
    mod = _load_script("benchmark_speechocean762.py")
    assert mod.arpabet_to_ipa("IH1") == "\u026a"
    assert mod.arpabet_to_ipa("TH") == "θ"
    assert mod.pearson_corr([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) > 0.999
    assert mod.spearman_corr([1.0, 2.0, 3.0], [10.0, 20.0, 100.0]) > 0.999
    assert mod.binary_roc_auc([1, 1, 0, 0], [-4.0, -3.0, -0.5, -0.1]) == 1.0
    cal = mod.fit_logistic_calibration([-5.0, -2.5, -0.2], [1.0, 5.0, 9.5])
    assert -6.0 <= cal["midpoint"] <= -0.5
    assert 0.3 <= cal["slope"] <= 3.0
