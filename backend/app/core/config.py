from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BHASHASCRIBE_",
        env_file=".env",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    app_name: str = "BhashaScribe"
    # CTranslate2 export on the Hub (or a local directory); loaded once at startup.
    model_id: str = "rahulmandal11/bhashascribe-whisper-small-ct2"
    model_version: str = "bhashascribe-whisper-small-v1"
    load_model: bool = True
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 0
    beam_size: int = 5
    # Transcriptions decoded at once; more only oversubscribes a small CPU.
    max_concurrent_jobs: int = 1

    # Live sessions each keep a core busy re-decoding; two fit the free 2-vCPU Space.
    max_live_sessions: int = 2
    live_max_session_sec: float = 300.0
    live_idle_timeout_sec: float = 30.0
    live_decode_interval_sec: float = 1.0
    live_endpoint_silence_sec: float = 0.7
    live_max_utterance_sec: float = 12.0
    # 5 is worth it on a GPU; on a small CPU it triples the wait for each final.
    live_final_beam_size: int = 1

    max_duration_sec: float = 300.0
    max_audio_mb: float = 25.0
    max_video_mb: float = 100.0

    cors_origins: list[str] = ["http://localhost:3000"]
    transcribe_rate_limit: str = "10/minute"
    feedback_rate_limit: str = "20/minute"
    log_level: str = "INFO"
    log_json: bool = True

    benchmarks_dir: Path = Path("../evaluation/results")
    feedback_dir: Path = Path("feedback")
    # Private HF dataset that feedback JSONL is synced to; unset keeps it local only.
    feedback_repo: str | None = None
    feedback_sync_minutes: float = 10.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
