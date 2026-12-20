from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from analyzer.core.security.auth_dependency import require_scope
from analyzer.pronunciation.multipart import read_pronunciation_upload
from analyzer.pronunciation.service import PronunciationService

router = APIRouter()

_PRONUNCIATION_SCOPE = "pronunciation"


@router.post("/pronunciation", dependencies=[Depends(require_scope(_PRONUNCIATION_SCOPE))])
async def pronunciation(request: Request) -> JSONResponse:
    upload = await read_pronunciation_upload(request)
    service: PronunciationService = request.app.state.pronunciation_service
    result = await service.assess(upload.audio_bytes, upload.reference_text)
    analysis = result.analysis
    return JSONResponse(
        status_code=200,
        content={
            "modelName": analysis.model_name,
            "accentMatched": analysis.accent_matched.value,
            "audioDuration": analysis.audio_duration,
            "speechDuration": analysis.speech_duration,
            "gopMean": analysis.gop_mean,
            "gopStd": analysis.gop_std,
            "npviVowel": analysis.npvi_vowel,
            "words": [
                {
                    "wordIndex": word.word_index,
                    "word": word.word,
                    "offset": word.offset,
                    "duration": word.duration,
                    "gopMean": word.gop_mean,
                    "expectedIpa": word.expected_ipa,
                    "spokenIpa": word.spoken_ipa,
                    "editOp": word.edit_op.value,
                    "phonemes": [
                        {
                            "symbol": phone.symbol,
                            "expectedIpa": phone.expected_ipa,
                            "spokenIpa": phone.spoken_ipa,
                            "gop": phone.gop,
                            "editOp": phone.edit_op.value,
                            "isVowel": phone.is_vowel,
                            "offset": phone.offset,
                            "duration": phone.duration,
                        }
                        for phone in word.phonemes
                    ],
                }
                for word in analysis.words
            ],
            "durationMs": result.duration_ms,
        },
    )
