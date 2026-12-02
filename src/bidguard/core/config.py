"""Application configuration for BidGuard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, Field, model_validator

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:  # pragma: no cover - fallback when pydantic-settings is absent
    BaseSettings = None  # type: ignore[assignment,misc]
    SettingsConfigDict = None  # type: ignore[assignment,misc]

try:
    from dotenv import dotenv_values
except ImportError:  # pragma: no cover - optional dotenv support
    dotenv_values = None  # type: ignore[assignment]


def _default_mcda_weights() -> dict[str, float]:
    return {
        "cost": 0.35,
        "technical": 0.30,
        "delivery": 0.15,
        "vendor": 0.15,
        "warranty": 0.05,
    }


_API_KEY_ENV_MAP: dict[str, tuple[str, ...]] = {
    "google_api_key": ("GOOGLE_API_KEY", "BIDGUARD_GOOGLE_API_KEY"),
    "openai_api_key": ("OPENAI_API_KEY", "BIDGUARD_OPENAI_API_KEY"),
    "data_gov_in_api_key": ("DATA_GOV_IN_API_KEY", "BIDGUARD_DATA_GOV_IN_API_KEY"),
    "news_api_key": ("NEWS_API_KEY", "BIDGUARD_NEWS_API_KEY"),
}

_PREFIXED_FIELDS = (
    "db_path",
    "default_currency",
    "tax_rate_pct",
    "freight_rate_per_km_ton",
    "commissioning_day_rate_inr",
    "usd_to_inr_rate",
    "mcda_weights",
)


def _load_env_mapping() -> dict[str, str]:
    merged: dict[str, str] = {}
    env_file = Path(".env")
    if dotenv_values is not None and env_file.is_file():
        for k, v in dotenv_values(env_file).items():
            if v is not None:
                merged[k] = v
    merged.update(os.environ)
    return merged


if BaseSettings is not None and SettingsConfigDict is not None:

    class BidGuardSettings(BaseSettings):
        """Central configuration for BidGuard commercial, scoring, and API settings."""

        model_config = SettingsConfigDict(
            env_prefix="BIDGUARD_",
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore",
        )

        db_path: Path = Path("bidguard.db")
        default_currency: str = "INR"
        tax_rate_pct: float = 18.0
        freight_rate_per_km_ton: float = 12.0
        commissioning_day_rate_inr: float = 25000.0
        usd_to_inr_rate: float = 84.0
        mcda_weights: dict[str, float] = Field(default_factory=_default_mcda_weights)

        google_api_key: str | None = Field(
            default=None,
            validation_alias=AliasChoices("GOOGLE_API_KEY", "BIDGUARD_GOOGLE_API_KEY"),
        )
        openai_api_key: str | None = Field(
            default=None,
            validation_alias=AliasChoices("OPENAI_API_KEY", "BIDGUARD_OPENAI_API_KEY"),
        )
        data_gov_in_api_key: str | None = Field(
            default=None,
            validation_alias=AliasChoices("DATA_GOV_IN_API_KEY", "BIDGUARD_DATA_GOV_IN_API_KEY"),
        )
        news_api_key: str | None = Field(
            default=None,
            validation_alias=AliasChoices("NEWS_API_KEY", "BIDGUARD_NEWS_API_KEY"),
        )

else:

    class BidGuardSettings(BaseModel):  # type: ignore[no-redef]
        """Central configuration for BidGuard commercial, scoring, and API settings."""

        db_path: Path = Path("bidguard.db")
        default_currency: str = "INR"
        tax_rate_pct: float = 18.0
        freight_rate_per_km_ton: float = 12.0
        commissioning_day_rate_inr: float = 25000.0
        usd_to_inr_rate: float = 84.0
        mcda_weights: dict[str, float] = Field(default_factory=_default_mcda_weights)

        google_api_key: str | None = None
        openai_api_key: str | None = None
        data_gov_in_api_key: str | None = None
        news_api_key: str | None = None

        @model_validator(mode="before")
        @classmethod
        def _apply_env_defaults(cls, data: Any) -> Any:
            if not isinstance(data, dict):
                return data
            values = dict(data)
            env = _load_env_mapping()

            for field_name in _PREFIXED_FIELDS:
                if field_name not in values:
                    env_key = f"BIDGUARD_{field_name.upper()}"
                    if env_key in env and env[env_key] != "":
                        values[field_name] = env[env_key]

            for field_name, env_keys in _API_KEY_ENV_MAP.items():
                if field_name not in values:
                    for env_key in env_keys:
                        if env_key in env and env[env_key] != "":
                            values[field_name] = env[env_key]
                            break

            return values
