"""ASGI entry point: ``uvicorn riskagent.api.server:app_from_env --factory``."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI

from riskagent.agent.bootstrap import build_runtime
from riskagent.api.app import create_app
from riskagent.config import load_config


def app_from_env() -> FastAPI:
    env = os.environ
    config = load_config(Path(env.get("RISKAGENT_CONFIG", "config/app.yaml")), env)
    return create_app(build_runtime(config, env), env.get("REVIEWER_API_KEY"))
