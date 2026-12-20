from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
from pathlib import Path

import numpy as np

_SAFE_ARTIFACT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_artifact_name(artifact_name: str) -> str:
    if not _SAFE_ARTIFACT_RE.fullmatch(artifact_name) or ".." in artifact_name:
        raise ValueError(f"Invalid artifact name: {artifact_name!r}")
    return artifact_name


def _resolve_within(base_dir: Path, target_path: Path) -> Path:
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(target_path)
    if target_real != base_real and not target_real.startswith(base_real + os.sep):
        raise ValueError(f"Path escapes base directory: {target_path}")
    return Path(target_real)


def compute_sha256(path: Path) -> str:
    resolved = _resolve_within(path.parent, path)
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256_file(artifact_path: Path) -> Path:
    base_dir = Path(os.path.realpath(artifact_path.parent))
    safe_artifact = _resolve_within(base_dir, artifact_path)
    digest = compute_sha256(safe_artifact)
    lock_path = _resolve_within(base_dir, base_dir / f"{safe_artifact.name}.sha256")
    lock_path.write_text(f"{digest}  {safe_artifact.name}\n", encoding="utf-8")
    return lock_path


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        return 0.0
    return float(np.dot(a_flat, b_flat) / denom)


def export_model(model_id: str, output_dir: Path, artifact_name: str, opset: int) -> None:
    import onnxruntime as ort
    import torch
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import Wav2Vec2ForCTC

    safe_name = _validate_artifact_name(artifact_name)
    safe_output_dir = _resolve_within(Path.cwd(), Path.cwd() / output_dir)
    safe_output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = _resolve_within(safe_output_dir, safe_output_dir / f"{safe_name}_fp32.onnx")
    int8_path = _resolve_within(safe_output_dir, safe_output_dir / f"{safe_name}.onnx")
    vocab_path = _resolve_within(safe_output_dir, safe_output_dir / "wav2vec2_vocab.json")

    downloaded_vocab = Path(hf_hub_download(repo_id=model_id, filename="vocab.json"))
    vocab = json.loads(downloaded_vocab.read_text(encoding="utf-8"))
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    model = Wav2Vec2ForCTC.from_pretrained(model_id)
    model.eval()

    dummy_input = torch.randn(1, 32000, dtype=torch.float32)
    with torch.no_grad():
        pt_logits = model(dummy_input).logits.cpu().numpy()

    export_kwargs: dict[str, object] = {
        "input_names": ["input_values"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_values": {0: "batch", 1: "time"},
            "logits": {0: "batch", 1: "frames"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, (dummy_input,), str(fp32_path), **export_kwargs)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    fp32_path.unlink(missing_ok=True)

    session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(None, {"input_values": dummy_input.numpy()})[0]
    sim = cosine_similarity(pt_logits, onnx_logits)
    top1_agreement = float(np.mean(np.argmax(pt_logits[0], axis=-1) == np.argmax(onnx_logits[0], axis=-1)))

    lock_path = write_sha256_file(int8_path)
    print(
        json.dumps(
            {
                "modelId": model_id,
                "onnxPath": str(int8_path),
                "sha256Path": str(lock_path),
                "vocabPath": str(vocab_path),
                "sizeMB": round(int8_path.stat().st_size / (1024 * 1024), 2),
                "cosineSimilarity": round(sim, 5),
                "top1FrameAgreement": round(top1_agreement, 5),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export wav2vec2 phoneme CTC model to dynamic int8 ONNX (Colab-ready).")
    parser.add_argument("--model-id", default="facebook/wav2vec2-xlsr-53-espeak-cv-ft")
    parser.add_argument("--output-dir", default="exported_models")
    parser.add_argument("--artifact-name", default="wav2vec2-xlsr53-espeak-int8-v1")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    safe_dir = _resolve_within(Path.cwd(), Path.cwd() / args.output_dir)
    safe_name = _validate_artifact_name(args.artifact_name)
    export_model(args.model_id, safe_dir, safe_name, args.opset)


if __name__ == "__main__":
    main()
