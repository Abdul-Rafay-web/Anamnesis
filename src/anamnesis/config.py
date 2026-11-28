"""Immutable, nested Pydantic v2 configuration for Anamnesis subsystems."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, PostgresDsn, RedisDsn, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_cloud_pg_url(raw: Any) -> Any:
    """Upgrade raw Neon/Railway/Supabase postgres:// URLs & sslmode=require for asyncpg."""
    if not isinstance(raw, str) or not raw.strip():
        return raw
    url = raw.strip()
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]

    parts = urlsplit(url)
    if not parts.query:
        return url
    cleaned_q: list[tuple[str, str]] = []
    for k, v in parse_qsl(parts.query, keep_blank_values=True):
        if k == "channel_binding":
            continue
        if k == "sslmode":
            cleaned_q.append(("ssl", v))
        else:
            cleaned_q.append((k, v))
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(cleaned_q), parts.fragment)
    )


_DEFAULT_OLTP_DSN = "postgresql+asyncpg://anamnesis_app:app_dev_pw@localhost:5432/anamnesis"
_DEFAULT_MIGRATION_DSN = (
    "postgresql+asyncpg://anamnesis_owner:owner_dev_pw@localhost:5432/anamnesis"
)
_DEFAULT_REDIS_DSN = "redis://localhost:6379/0"
_DEFAULT_JWT_SECRET = "dev-only-jwt-secret-change-me-in-prod-32bytes"  # noqa: S105
_DEFAULT_KEK_B64 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="


class DatabaseSettings(BaseModel):
    """Dual-pool PostgreSQL configuration separating live OLTP from batch jobs."""

    model_config = ConfigDict(frozen=True)

    oltp_url: PostgresDsn = Field(default=PostgresDsn(_DEFAULT_OLTP_DSN))
    job_url: PostgresDsn = Field(default=PostgresDsn(_DEFAULT_OLTP_DSN))
    migration_url: PostgresDsn = Field(default=PostgresDsn(_DEFAULT_MIGRATION_DSN))
    oltp_pool_size: int = Field(default=10, ge=1, le=100)
    oltp_max_overflow: int = Field(default=5, ge=0, le=50)
    oltp_statement_timeout_ms: int = Field(default=2000, ge=100, le=30000)
    job_pool_size: int = Field(default=4, ge=1, le=50)
    job_max_overflow: int = Field(default=2, ge=0, le=25)
    job_statement_timeout_ms: int = Field(default=60000, ge=1000, le=600000)
    min_pgvector_version: tuple[int, int, int] = (0, 8, 0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_urls(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for key in ("oltp_url", "job_url", "migration_url"):
            if key in out:
                out[key] = normalize_cloud_pg_url(out[key])
        return out


class RedisSettings(BaseModel):
    """Redis Streams, Lua fencing leases, outbox, and cache configuration."""

    model_config = ConfigDict(frozen=True)

    url: RedisDsn = Field(default=RedisDsn(_DEFAULT_REDIS_DSN))
    max_connections: int = Field(default=50, ge=5, le=500)
    socket_timeout_s: float = Field(default=2.0, gt=0.0, le=30.0)
    shard_count: int = Field(default=16, ge=1, le=256)
    lease_ttl_ms: int = Field(default=15000, ge=3000, le=60000)
    outbox_max_events: int = Field(default=500, ge=50, le=5000)


class DeepgramSettings(BaseModel):
    """Streaming Nova-3 Medical speech-to-text configuration."""

    model_config = ConfigDict(frozen=True)

    api_key: SecretStr = Field(default=SecretStr("dev-placeholder-key"))
    url: str = "wss://api.deepgram.com/v1/listen"
    model: str = "nova-3-medical"
    language: str = "en"
    sample_rate_hz: int = Field(default=16000, ge=8000, le=48000)
    endpointing_ms: int = Field(default=300, ge=50, le=2000)
    utterance_end_ms: int = Field(default=1000, ge=300, le=5000)
    mip_opt_out: bool = True
    ring_buffer_seconds: int = Field(default=10, ge=2, le=60)


class GroqSettings(BaseModel):
    """Server-side LLM settings for post-visit clinical SOAP note drafting."""

    model_config = ConfigDict(frozen=True)

    api_key: SecretStr = Field(default=SecretStr(""))
    model: str = "openai/gpt-oss-120b"
    base_url: str = "https://api.groq.com/openai/v1/chat/completions"
    timeout_s: float = Field(default=25.0, gt=1.0, le=120.0)


class SecuritySettings(BaseModel):
    """Authentication, token lifetimes, and envelope encryption keys."""

    model_config = ConfigDict(frozen=True)

    jwt_secret_key: SecretStr = Field(default=SecretStr(_DEFAULT_JWT_SECRET))
    jwt_algorithm: Literal["HS256", "EdDSA"] = "HS256"
    access_token_ttl_minutes: int = Field(default=15, ge=1, le=120)
    refresh_token_ttl_days: int = Field(default=14, ge=1, le=90)
    master_kek_b64: SecretStr = Field(default=SecretStr(_DEFAULT_KEK_B64))


class EmitSettings(BaseModel):
    """Card stability hold, calibrated thresholds, and alert-fatigue limits."""

    model_config = ConfigDict(frozen=True)

    show_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    redisplay_after_decline: float = Field(default=0.92, ge=0.0, le=1.0)
    stability_hold_ms: int = Field(default=800, ge=0, le=5000)
    max_cards_per_minute: int = Field(default=3, ge=1, le=30)
    pending_timeout_ms: int = Field(default=20000, ge=1000, le=120000)
    max_pending_turns: int = Field(default=2, ge=1, le=10)
    backpressure_lag_threshold: int = Field(default=200, ge=10, le=10000)


class Settings(BaseSettings):
    """Root application settings resolved from ANAMNESIS_* environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="ANAMNESIS_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True
    readiness_timeout_s: float = Field(default=0.5, gt=0.05, le=5.0)

    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    deepgram: DeepgramSettings = Field(default_factory=DeepgramSettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    emit: EmitSettings = Field(default_factory=EmitSettings)

    @model_validator(mode="before")
    @classmethod
    def _upgrade_legacy_flat_keys(cls, data: Any) -> Any:
        """Accept legacy flat ANAMNESIS_DATABASE_URL / ANAMNESIS_REDIS_URL seamlessly."""
        if not isinstance(data, dict):
            return data
        upgraded = dict(data)
        legacy_db_url = upgraded.pop("database_url", None)
        legacy_pool_size = upgraded.pop("db_pool_size", None)
        if legacy_db_url is not None or legacy_pool_size is not None:
            db_dict = dict(upgraded.get("db") or {})
            if legacy_db_url is not None and "oltp_url" not in db_dict:
                db_dict["oltp_url"] = legacy_db_url
                db_dict.setdefault("job_url", legacy_db_url)
            if legacy_pool_size is not None and "oltp_pool_size" not in db_dict:
                db_dict["oltp_pool_size"] = legacy_pool_size
            upgraded["db"] = db_dict

        legacy_redis_url = upgraded.pop("redis_url", None)
        if legacy_redis_url is not None:
            redis_dict = dict(upgraded.get("redis") or {})
            redis_dict.setdefault("url", legacy_redis_url)
            upgraded["redis"] = redis_dict
        return upgraded


@lru_cache
def get_settings() -> Settings:
    """Return cached immutable Settings singleton."""
    return Settings()
