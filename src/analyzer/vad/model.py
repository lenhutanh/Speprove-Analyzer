from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from analyzer.config.vad_limits import VAD_LIMITS
from analyzer.core.logging.logger import get_logger

_logger = get_logger("analyzer.vad_model")

_REQUIRED_INPUTS = frozenset({"input", "state", "sr"})
_REQUIRED_OUTPUTS = frozenset({"output", "stateN"})
_STATE_SHAPE = (2, 1, 128)
_PCM16_SCALE = 32768.0


@dataclass(frozen=True)
class VadFrameAnalysis:
    speech_mask: NDArray[np.bool_]
    total_samples: int
    speech_seconds: float
    total_seconds: float


class VadModel:
    def __init__(self, model_path: str, intra_op_threads: int = 1) -> None:
        self._model_path = Path(model_path)
        self._intra_op_threads = intra_op_threads
        self._session: ort.InferenceSession | None = None
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready and self._session is not None

    async def check_ready(self) -> bool:
        return self.is_ready

    def load(self) -> None:
        self._ready = False
        self._session = None
        if not self._model_path.is_file():
            raise FileNotFoundError(f"VAD model file not found: {self._model_path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = self._intra_op_threads
        options.inter_op_num_threads = 1

        session = ort.InferenceSession(
            str(self._model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        input_names = {item.name for item in session.get_inputs()}
        output_names = {item.name for item in session.get_outputs()}
        if not _REQUIRED_INPUTS.issubset(input_names) or not _REQUIRED_OUTPUTS.issubset(
            output_names
        ):
            raise ValueError("VAD model ONNX signature does not match expected tensors")

        self._session = session
        self._warmup()
        self._ready = True
        _logger.info("vad model loaded", extra={"intraOpThreads": self._intra_op_threads})

    def _warmup(self) -> None:
        dummy_pcm = bytes(VAD_LIMITS.window_samples * VAD_LIMITS.sample_width_bytes)
        self.measure_pcm16(dummy_pcm)

    def analyze_pcm16(self, pcm_bytes: bytes) -> VadFrameAnalysis:
        session = self._session
        if session is None:
            raise RuntimeError("VAD model is not loaded")

        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / _PCM16_SCALE
        total_samples = int(samples.shape[0])
        if total_samples == 0:
            return VadFrameAnalysis(
                speech_mask=np.zeros(0, dtype=np.bool_),
                total_samples=0,
                speech_seconds=0.0,
                total_seconds=0.0,
            )

        total_seconds = round(total_samples / VAD_LIMITS.sample_rate, 3)
        window = VAD_LIMITS.window_samples
        context_size = VAD_LIMITS.context_samples
        sr = np.array(VAD_LIMITS.sample_rate, dtype=np.int64)
        state = np.zeros(_STATE_SHAPE, dtype=np.float32)
        context = np.zeros(context_size, dtype=np.float32)

        num_windows = (total_samples + window - 1) // window
        speech_mask = np.zeros(num_windows, dtype=np.bool_)
        speech_windows = 0

        for idx, start in enumerate(range(0, total_samples, window)):
            chunk = samples[start : start + window]
            if chunk.shape[0] < window:
                chunk = np.pad(chunk, (0, window - chunk.shape[0]))
            window_input = np.concatenate((context, chunk))[np.newaxis, :]
            outputs = session.run(
                None,
                {"input": window_input, "state": state, "sr": sr},
            )
            prob = float(outputs[0][0, 0])
            state = outputs[1]
            context = chunk[-context_size:]
            if prob >= VAD_LIMITS.speech_threshold:
                speech_mask[idx] = True
                speech_windows += 1

        raw_speech_seconds = speech_windows * (window / VAD_LIMITS.sample_rate)
        speech_seconds = round(min(raw_speech_seconds, total_seconds), 3)
        return VadFrameAnalysis(
            speech_mask=speech_mask,
            total_samples=total_samples,
            speech_seconds=speech_seconds,
            total_seconds=total_seconds,
        )

    def measure_pcm16(self, pcm_bytes: bytes) -> tuple[float, float]:
        analysis = self.analyze_pcm16(pcm_bytes)
        return analysis.speech_seconds, analysis.total_seconds
