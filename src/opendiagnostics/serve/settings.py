"""The inference service's settings.

Configuration comes from the environment, read and checked once at startup:

| Variable | Default | Meaning |
|---|---|---|
| ``WEIGHTS_CACHE`` | required | writable folder for downloaded runs and checkpoints |
| ``WEIGHTS_BASE_URL`` | the public weights URL | where the bucket is read from |
| ``REFRESH_SECONDS`` | ``600`` | how often to check the catalog; ``0`` checks only at startup |
| ``LISTEN_ADDRESS`` | ``:8080`` | ``host:port`` to listen on |
| ``ATTRIBUTION_STEPS`` | ``16`` | Integrated Gradients steps per explanation |
| ``WORKERS`` | ``1`` | LitServe worker processes; each holds every model |
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field, HttpUrl, ValidationError

from opendiagnostics.publish import WEIGHTS_URL


class Settings(BaseModel):
    weights_cache: Path
    weights_base_url: HttpUrl = HttpUrl(WEIGHTS_URL)
    refresh_seconds: int = Field(600, ge=0)
    listen_address: str = ":8080"
    attribution_steps: int = Field(16, ge=1, le=256)
    workers: int = Field(1, ge=1, le=8)

    @property
    def host_port(self) -> tuple[str, int]:
        host, _, port = self.listen_address.rpartition(":")
        return host or "0.0.0.0", int(port)


def settings_from(environ: dict[str, str]) -> Settings:
    values = {n: environ[n.upper()] for n in Settings.model_fields if n.upper() in environ}
    try:
        return Settings.model_validate(values)
    except ValidationError as error:
        problems = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in error.errors())
        raise SystemExit(f"invalid configuration: {problems}. WEIGHTS_CACHE is required.") from None


def load_settings() -> Settings:
    return settings_from(dict(os.environ))
