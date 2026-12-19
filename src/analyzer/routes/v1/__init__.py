from fastapi import APIRouter

from analyzer.routes.v1.vad import router as vad_router

router = APIRouter(prefix="/v1")
router.include_router(vad_router)
