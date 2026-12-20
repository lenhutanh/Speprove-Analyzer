import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from analyzer.config.pronunciation_limits import PRONUNCIATION_LIMITS
from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.core.logging.logger import get_logger
from analyzer.vad.model import VadFrameAnalysis

_logger = get_logger("analyzer.pronunciation_model")


class OnnxSessionLike(Protocol):
    def get_inputs(self) -> list[object]: ...

    def get_outputs(self) -> list[object]: ...

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, NDArray[np.float32]],
    ) -> list[NDArray[np.float32]]: ...


def _read_expected_sha256(sha256_path: Path) -> str:
    content = sha256_path.read_text(encoding="utf-8").strip()
    token = content.split()[0] if content else ""
    if len(token) != PRONUNCIATION_LIMITS.sha256_hex_length:
        raise ValueError(f"Invalid SHA-256 lock file: {sha256_path}")
    return token.lower()


def verify_file_sha256(file_path: Path, sha256_path: Path) -> None:
    expected = _read_expected_sha256(sha256_path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(PRONUNCIATION_LIMITS.hash_read_chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    if actual != expected:
        raise ValueError("Pronunciation model SHA-256 checksum mismatch")


def load_vocab(
    vocab_path: Path,
) -> tuple[dict[str, int], dict[int, str], int, frozenset[int]]:
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Pronunciation vocab file not found: {vocab_path}")
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Pronunciation vocab must be a non-empty object")
    vocab: dict[str, int] = {}
    id_to_token: dict[int, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, int):
            raise ValueError("Pronunciation vocab entries must map str -> int")
        vocab[key] = value
        id_to_token[value] = key
    blank_id = vocab.get(PRONUNCIATION_LIMITS.blank_token, 0)
    special_ids = frozenset(
        vocab[tok] for tok in PRONUNCIATION_LIMITS.special_tokens if tok in vocab
    ) | {blank_id}
    return vocab, id_to_token, blank_id, special_ids


def normalize_waveform(samples: NDArray[np.float32]) -> NDArray[np.float32]:
    if samples.size == 0:
        return samples
    mean = float(np.mean(samples))
    var = float(np.var(samples))
    scale = float(np.sqrt(var + PRONUNCIATION_LIMITS.norm_eps))
    return ((samples - mean) / scale).astype(np.float32)


def log_softmax_2d(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    max_val = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_val
    log_sum = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    result: NDArray[np.float32] = np.asarray(shifted - log_sum, dtype=np.float32)
    return result


def plan_vad_chunks(
    total_samples: int,
    speech_mask: NDArray[np.bool_],
    sample_rate: int = PRONUNCIATION_LIMITS.sample_rate,
    max_chunk_seconds: float = PRONUNCIATION_LIMITS.max_chunk_seconds,
) -> list[tuple[int, int]]:
    if total_samples <= 0:
        return []
    max_samples = int(max_chunk_seconds * sample_rate)
    if total_samples <= max_samples:
        return [(0, total_samples)]

    window_samples = VAD_LIMITS.window_samples
    min_samples = max(int(PRONUNCIATION_LIMITS.min_chunk_seconds * sample_rate), window_samples)
    chunks: list[tuple[int, int]] = []
    start = 0

    while start < total_samples:
        hard_end = min(start + max_samples, total_samples)
        if hard_end >= total_samples:
            chunks.append((start, total_samples))
            break

        search_start = min(start + max(min_samples, max_samples // 2), hard_end)
        win_start = search_start // window_samples
        win_end = min(hard_end // window_samples, speech_mask.shape[0])

        split_sample = hard_end
        for win_idx in range(win_end - 1, win_start - 1, -1):
            if not speech_mask[win_idx]:
                candidate = (win_idx + 1) * window_samples
                if start + min_samples <= candidate <= hard_end:
                    split_sample = candidate
                    break

        chunks.append((start, split_sample))
        start = split_sample

    return chunks


class PronunciationModel:
    def __init__(
        self,
        model_path: str | None,
        vocab_path: str,
        sha256_path: str | None = None,
        intra_op_threads: int = 1,
    ) -> None:
        self._model_path = Path(model_path) if model_path is not None else None
        self._vocab_path = Path(vocab_path)
        self._sha256_path = Path(sha256_path) if sha256_path is not None else None
        self._intra_op_threads = intra_op_threads
        self._session: OnnxSessionLike | None = None
        self._input_name: str = "input_values"
        self._vocab: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        self._blank_id: int = 0
        self._special_token_ids: frozenset[int] = frozenset({0})
        self._ready = False

    @property
    def is_configured(self) -> bool:
        return self._model_path is not None

    @property
    def model_name(self) -> str:
        if self._model_path is None:
            return PRONUNCIATION_LIMITS.default_model_name
        return self._model_path.stem

    @property
    def is_ready(self) -> bool:
        return self._ready and self._session is not None

    @property
    def vocab(self) -> dict[str, int]:
        return self._vocab

    @property
    def id_to_token(self) -> dict[int, str]:
        return self._id_to_token

    @property
    def blank_id(self) -> int:
        return self._blank_id

    @property
    def special_token_ids(self) -> frozenset[int]:
        return self._special_token_ids

    async def check_ready(self) -> bool:
        return self.is_ready

    def load(self) -> None:
        self._ready = False
        self._session = None
        if self._model_path is None:
            return
        if not self._model_path.is_file():
            raise FileNotFoundError(f"Pronunciation model file not found: {self._model_path}")

        checksum_path = self._sha256_path
        if checksum_path is None:
            sidecar = Path(f"{self._model_path}.sha256")
            if sidecar.is_file():
                checksum_path = sidecar
        if checksum_path is not None:
            verify_file_sha256(self._model_path, checksum_path)

        vocab, id_to_token, blank_id, special_ids = load_vocab(self._vocab_path)

        options = ort.SessionOptions()
        options.intra_op_num_threads = self._intra_op_threads
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = False

        session = ort.InferenceSession(
            str(self._model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if not inputs or not outputs:
            raise ValueError("Pronunciation ONNX model has missing inputs or outputs")

        self._input_name = inputs[0].name
        self._vocab = vocab
        self._id_to_token = id_to_token
        self._blank_id = blank_id
        self._special_token_ids = special_ids
        self._session = session
        self._warmup()
        self._ready = True
        _logger.info(
            "pronunciation model loaded",
            extra={
                "intraOpThreads": self._intra_op_threads,
                "vocabSize": len(vocab),
            },
        )

    def _warmup(self) -> None:
        min_samples = int(PRONUNCIATION_LIMITS.min_chunk_seconds * PRONUNCIATION_LIMITS.sample_rate)
        dummy = np.zeros((1, min_samples), dtype=np.float32)
        self._infer_raw(dummy)

    def _infer_raw(self, batch_wave: NDArray[np.float32]) -> NDArray[np.float32]:
        session = self._session
        if session is None:
            raise RuntimeError("Pronunciation model is not loaded")
        outputs = session.run(None, {self._input_name: batch_wave})
        logits = np.asarray(outputs[0], dtype=np.float32)
        if logits.ndim == 3:
            logits = logits[0]
        return log_softmax_2d(logits)

    def infer_pcm16(
        self,
        pcm_bytes: bytes,
        vad_analysis: VadFrameAnalysis,
    ) -> NDArray[np.float32]:
        samples = (
            np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
            / PRONUNCIATION_LIMITS.pcm16_scale
        )
        total_samples = int(samples.shape[0])
        if total_samples == 0:
            return np.zeros((0, len(self._vocab)), dtype=np.float32)

        sample_rate = PRONUNCIATION_LIMITS.sample_rate
        min_samples = int(PRONUNCIATION_LIMITS.min_chunk_seconds * sample_rate)
        overlap_samples = int(PRONUNCIATION_LIMITS.chunk_overlap_seconds * sample_rate)
        chunks = plan_vad_chunks(total_samples, vad_analysis.speech_mask, sample_rate=sample_rate)

        stitched: list[NDArray[np.float32]] = []
        for start, end in chunks:
            ext_start = max(0, start - overlap_samples)
            ext_end = min(total_samples, end + overlap_samples)
            segment = samples[ext_start:ext_end]
            pad_tail = 0
            if segment.shape[0] < min_samples:
                pad_tail = min_samples - segment.shape[0]
                segment = np.pad(segment, (0, pad_tail))

            normed = normalize_waveform(segment)[np.newaxis, :]
            chunk_log_probs = self._infer_raw(normed)
            ext_len = segment.shape[0]
            num_frames = chunk_log_probs.shape[0]

            if num_frames == 0:
                continue

            left_trim = round((start - ext_start) * num_frames / ext_len)
            right_keep = round((end - ext_start) * num_frames / ext_len)
            if pad_tail > 0:
                max_valid = max(1, round((ext_end - ext_start) * num_frames / ext_len))
                right_keep = min(right_keep, max_valid)
            left_trim = max(0, min(left_trim, num_frames - 1))
            right_keep = max(left_trim + 1, min(right_keep, num_frames))
            stitched.append(chunk_log_probs[left_trim:right_keep])

        if not stitched:
            return np.zeros((0, len(self._vocab)), dtype=np.float32)
        return np.concatenate(stitched, axis=0).astype(np.float32)
