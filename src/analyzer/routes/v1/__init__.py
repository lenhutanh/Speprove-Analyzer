from fastapi import APIRouter

from analyzer.routes.v1.pronunciation import router as pronunciation_router
from analyzer.routes.v1.speech_features import router as speech_features_router
from analyzer.routes.v1.vad import router as vad_router

router = APIRouter(prefix="/v1")
router.include_router(vad_router)
router.include_router(speech_features_router)
router.include_router(pronunciation_router)
