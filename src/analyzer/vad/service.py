import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import anyio

from analyzer.audio.audio_decoder import DecodedAudio, decode_to_pcm16
from analyzer.config.settings import Settings
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.logging.logger import get_logger
from analyzer.vad.model import VadModel

_logger = get_logger("analyzer.vad")

AudioDecoder = Callable[..., Awaitable[DecodedAudio]]


@dataclass(frozen=True)
class VadResult:
    speech_seconds: float
    total_seconds: float
    duration_ms: int


class VadService:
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

    async def measure_audio(self, audio_bytes: bytes) -> VadResult:
        if not self._model.is_ready:
            raise AppError(ERROR_CODES.SYS_004, message="VAD model not ready")

        start = time.perf_counter()
        decoded = await self._decoder(
            audio_bytes,
            max_duration_seconds=self._settings.max_audio_duration_seconds,
            timeout_seconds=self._settings.decoder_timeout_seconds,
        )
        speech_seconds, total_seconds = await anyio.to_thread.run_sync(
            self._model.measure_pcm16,
            decoded.pcm_bytes,
            limiter=self._limiter,
        )
        duration_ms = round((time.perf_counter() - start) * 1000)

        _logger.info(
            "vad measured",
            extra={
                "speechSeconds": speech_seconds,
                "totalSeconds": total_seconds,
                "durationMs": duration_ms,
                "decoderExitCode": decoded.exit_code,
                "format": decoded.audio_format.value,
            },
        )
        return VadResult(
            speech_seconds=speech_seconds,
            total_seconds=total_seconds,
            duration_ms=duration_ms,
        )
