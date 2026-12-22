import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_script(name: str) -> Any:
    script_path = _ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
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


def test_benchmark_ranks_average_ties() -> None:
    mod = _load_script("benchmark_speechocean762.py")
    assert mod._ranks(np.array([5.0, 1.0, 5.0, 9.0])).tolist() == [2.5, 1.0, 2.5, 4.0]


def test_benchmark_scores_every_dataset_phone() -> None:
    mod = _load_script("benchmark_speechocean762.py")
    vocab = json.loads((_ROOT / "models" / "wav2vec2_vocab.json").read_text(encoding="utf-8"))
    words = [
        {"text": "YOU", "phones": ["Y", "UW0"], "accuracy": 10, "phones-accuracy": [2.0, 2.0]},
        {"text": "ABOUT", "phones": ["AH0", "B", "AW1", "T"]},
    ]
    canonical = mod.dataset_pronunciation(words, vocab)
    assert [p.symbol for p in canonical.words[0].phones] == ["j", "u\u02d0"]
    assert [p.symbol for p in canonical.words[1].phones] == ["ə", "b", "aʊ", "t"]
    assert all(mod.arpabet_to_ipa(phone) in vocab for phone in mod.ARPABET_TO_IPA)


def test_benchmark_audit_lists_lowest_correct_words_first() -> None:
    mod = _load_script("benchmark_speechocean762.py")
    audit = mod.lowest_mean_gop({"you": [-8.0] * 5, "hello": [-0.5] * 5, "rare": [-20.0]})
    assert [item["key"] for item in audit] == ["you", "hello"]
