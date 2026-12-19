import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import anyio

from analyzer.audio.audio_decoder import DecodedAudio, decode_to_pcm16
from analyzer.config.settings import Settings
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.logging.logger import get_logger
from analyzer.features.acoustic import AcousticMetrics, extract_acoustic_metrics
from analyzer.vad.model import VadModel

_logger = get_logger("analyzer.speech_features")

AudioDecoder = Callable[..., Awaitable[DecodedAudio]]


@dataclass(frozen=True)
class SpeechFeaturesResult:
    metrics: AcousticMetrics
    duration_ms: int


class SpeechFeaturesService:
    def __init__(
        self,
        settings: Settings,
        model: VadModel,
        decoder: AudioDecoder = decode_to_pcm16,
    ) -> None:
        self._settings = settings
        self._model = model
        self._decoder = decoder
        self._limiter = anyio.CapacityLimiter(settings.max_concurrent_requests)

    def _extract_sync(self, pcm_bytes: bytes) -> AcousticMetrics:
        vad_analysis = self._model.analyze_pcm16(pcm_bytes)
        return extract_acoustic_metrics(pcm_bytes, vad_analysis)

    async def extract_audio_features(self, audio_bytes: bytes) -> SpeechFeaturesResult:
        if not self._model.is_ready:
            raise AppError(ERROR_CODES.SYS_004, message="VAD model not ready")

        start = time.perf_counter()
        decoded = await self._decoder(
            audio_bytes,
            max_duration_seconds=self._settings.max_audio_duration_seconds,
            timeout_seconds=self._settings.decoder_timeout_seconds,
        )
        metrics = await anyio.to_thread.run_sync(
            self._extract_sync,
            decoded.pcm_bytes,
            limiter=self._limiter,
        )
        duration_ms = round((time.perf_counter() - start) * 1000)

        _logger.info(
            "speech features measured",
            extra={
                "speechSeconds": metrics.speech_seconds,
                "totalSeconds": metrics.total_seconds,
                "speechRatio": metrics.speech_ratio,
                "snrDb": metrics.snr_db,
                "clippingRatio": metrics.clipping_ratio,
                "voicedRatio": metrics.voiced_ratio,
                "durationMs": duration_ms,
                "decoderExitCode": decoded.exit_code,
                "format": decoded.audio_format.value,
            },
        )
        return SpeechFeaturesResult(metrics=metrics, duration_ms=duration_ms)
