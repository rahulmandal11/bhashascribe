from fastapi import APIRouter

from app.api.v1 import benchmarks, feedback, health, languages, stream, transcribe

api_router = APIRouter(prefix="/api/v1")
for module in (health, languages, transcribe, stream, benchmarks, feedback):
    api_router.include_router(module.router)
