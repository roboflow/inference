from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from inference.core.env import METRICS_COLLECTOR_BASE_URL
from inference.core.utils.url_utils import wrap_url

_USAGE_BASE_URL = METRICS_COLLECTOR_BASE_URL.rstrip("/")


class TelemetrySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="telemetry_")

    api_usage_endpoint_url: str = f"{_USAGE_BASE_URL}/usage/inference"
    api_plan_endpoint_url: str = f"{_USAGE_BASE_URL}/usage/plan"
    api_plan_cache_ttl_seconds: int = Field(default=86400, ge=60, le=86400)
    webrtc_plans_endpoint_url: str = f"{_USAGE_BASE_URL}/webrtc_plans"
    flush_interval: int = Field(default=10, ge=10, le=300)
    use_persistent_queue: Optional[bool] = True
    queue_size: int = Field(default=10, ge=10, le=10000)

    @model_validator(mode="after")
    def check_values(cls, inst: TelemetrySettings):
        inst.flush_interval = min(max(inst.flush_interval, 10), 300)
        inst.queue_size = min(max(inst.queue_size, 10), 10000)
        # Wrap in the validator (not in the field defaults) so that
        # TELEMETRY_* env overrides are routed through the secure gateway too.
        inst.api_usage_endpoint_url = wrap_url(inst.api_usage_endpoint_url)
        inst.api_plan_endpoint_url = wrap_url(inst.api_plan_endpoint_url)
        inst.webrtc_plans_endpoint_url = wrap_url(inst.webrtc_plans_endpoint_url)
        return inst


@lru_cache
def get_telemetry_settings() -> TelemetrySettings:
    return TelemetrySettings()
