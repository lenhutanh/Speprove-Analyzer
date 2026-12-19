from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from analyzer.audio.stream_reader import read_limited_body
from analyzer.core.security.auth_dependency import require_scope
from analyzer.features.service import SpeechFeaturesService

router = APIRouter()

_SPEECH_FEATURES_SCOPE = "speech-features"


@router.post("/speech-features", dependencies=[Depends(require_scope(_SPEECH_FEATURES_SCOPE))])
async def speech_features(request: Request) -> JSONResponse:
    audio_bytes = await read_limited_body(request)
    service: SpeechFeaturesService = request.app.state.speech_features_service
    result = await service.extract_audio_features(audio_bytes)
    metrics = result.metrics
    return JSONResponse(
        status_code=200,
        content={
            "speechSeconds": metrics.speech_seconds,
            "totalSeconds": metrics.total_seconds,
            "speechRatio": metrics.speech_ratio,
            "snrDb": metrics.snr_db,
            "clippingRatio": metrics.clipping_ratio,
            "voicedRatio": metrics.voiced_ratio,
            "f0MeanHz": metrics.f0_mean_hz,
            "f0SdSemitones": metrics.f0_sd_semitones,
            "f0RangeSemitones": metrics.f0_range_semitones,
            "intensitySdDb": metrics.intensity_sd_db,
            "intensityRangeDb": metrics.intensity_range_db,
            "durationMs": result.duration_ms,
        },
    )
