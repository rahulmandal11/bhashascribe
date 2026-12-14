from pydantic import BaseModel


class LanguageInfo(BaseModel):
    code: str
    name: str
    native_name: str


class LanguagesResponse(BaseModel):
    languages: list[LanguageInfo]
    auto_detect: bool = True
