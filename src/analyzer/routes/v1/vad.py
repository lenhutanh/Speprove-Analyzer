from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from analyzer.audio.stream_reader import read_limited_body
from analyzer.core.security.auth_dependency import require_scope
from analyzer.vad.service import VadService

router = APIRouter()

_VAD_SCOPE = "vad"


@router.post("/vad", dependencies=[Depends(require_scope(_VAD_SCOPE))])
async def vad(request: Request) -> JSONResponse:
    audio_bytes = await read_limited_body(request)
    service: VadService = request.app.state.vad_service
    result = await service.measure_audio(audio_bytes)
    return JSONResponse(
        status_code=200,
        content={
            "speechSeconds": result.speech_seconds,
            "totalSeconds": result.total_seconds,
            "durationMs": result.duration_ms,
        },
    )
