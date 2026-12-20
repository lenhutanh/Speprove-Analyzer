import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import anyio

from analyzer.audio.audio_decoder import DecodedAudio, decode_to_pcm16
from analyzer.config.settings import Settings
from analyzer.core.errors.error_codes import ERROR_CODES, AppError
from analyzer.core.logging.logger import get_logger
from analyzer.pronunciation.ctc_gop import PronunciationAnalysis, score_pronunciation
from analyzer.pronunciation.g2p import CanonicalPronunciation, EspeakG2P
from analyzer.pronunciation.model import PronunciationModel
from analyzer.vad.model import VadModel

_logger = get_logger("analyzer.pronunciation")

AudioDecoder = Callable[..., Awaitable[DecodedAudio]]


@dataclass(frozen=True)
class PronunciationResult:
    analysis: PronunciationAnalysis
    duration_ms: int


class PronunciationService:
    def __init__(
        self,
        settings: Settings,
        vad_model: VadModel,
        pronunciation_model: PronunciationModel,
        g2p: EspeakG2P | None = None,
        decoder: AudioDecoder = decode_to_pcm16,
    ) -> None:
        self._settings = settings
        self._vad_model = vad_model
        self._pronunciation_model = pronunciation_model
        self._g2p = (
            g2p
            if g2p is not None
            else EspeakG2P(timeout_seconds=settings.pronunciation_espeak_timeout_seconds)
        )
        self._decoder = decoder
        self._limiter = anyio.CapacityLimiter(settings.pronunciation_max_concurrent)

    def _assess_sync(
        self,
        pcm_bytes: bytes,
        candidates: list[CanonicalPronunciation],
    ) -> PronunciationAnalysis:
        vad_analysis = self._vad_model.analyze_pcm16(pcm_bytes)
        log_probs = self._pronunciation_model.infer_pcm16(pcm_bytes, vad_analysis)
        return score_pronunciation(
            log_probs=log_probs,
            candidates=candidates,
            id_to_token=self._pronunciation_model.id_to_token,
            audio_duration=vad_analysis.total_seconds,
            speech_duration=vad_analysis.speech_seconds,
            blank_id=self._pronunciation_model.blank_id,
            special_token_ids=self._pronunciation_model.special_token_ids,
            model_name=self._pronunciation_model.model_name,
        )

    async def assess(self, audio_bytes: bytes, reference_text: str) -> PronunciationResult:
        if not self._vad_model.is_ready:
            raise AppError(ERROR_CODES.SYS_004, message="VAD model not ready")
        if not self._pronunciation_model.is_ready:
            raise AppError(ERROR_CODES.SYS_004, message="Pronunciation model not ready")

        start = time.perf_counter()
        decoded = await self._decoder(
            audio_bytes,
            max_duration_seconds=self._settings.max_audio_duration_seconds,
            timeout_seconds=self._settings.decoder_timeout_seconds,
        )
        del audio_bytes

        candidates = await self._g2p.phonemize(
            reference_text=reference_text,
            vocab=self._pronunciation_model.vocab,
        )
        if not candidates or not any(c.flat_phones for c in candidates):
            raise AppError(ERROR_CODES.REQ_001, message="referenceText produced no phonemes")

        analysis = await anyio.to_thread.run_sync(
            self._assess_sync,
            decoded.pcm_bytes,
            candidates,
            limiter=self._limiter,
        )
        duration_ms = round((time.perf_counter() - start) * 1000)

        _logger.info(
            "pronunciation assessed",
            extra={
                "accentMatched": analysis.accent_matched,
                "audioDuration": analysis.audio_duration,
                "speechDuration": analysis.speech_duration,
                "wordCount": len(analysis.words),
                "gopMean": analysis.gop_mean,
                "npviVowel": analysis.npvi_vowel,
                "durationMs": duration_ms,
                "decoderExitCode": decoded.exit_code,
                "format": decoded.audio_format.value,
            },
        )
        return PronunciationResult(analysis=analysis, duration_ms=duration_ms)
