from fastapi import APIRouter

from app.core.languages import LANGUAGES
from app.schemas.languages import LanguageInfo, LanguagesResponse

router = APIRouter(tags=["transcription"])


@router.get("/languages", response_model=LanguagesResponse)
async def languages() -> LanguagesResponse:
    return LanguagesResponse(
        languages=[
            LanguageInfo(code=lang.code, name=lang.name, native_name=lang.native_name)
            for lang in LANGUAGES.values()
        ]
    )
