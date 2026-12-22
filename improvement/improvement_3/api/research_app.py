"""Opt-in research registry application; never launches the fictional demo."""
from __future__ import annotations

import os
from functools import partial
from pathlib import Path

from fastapi import FastAPI

from .app import create_app
from .research_resources import checked_path,create_research_registry


def create_research_app() -> FastAPI:
    """Read exact owner configuration; initialize no models and authorize no LLM.

    Uvicorn may use this factory only when the owner explicitly starts a server.
    Initial research resources are registered, not operational, until AG5.3B.
    """
    root = Path(__file__).resolve().parents[3]
    config = checked_path(Path(os.environ['POOLADAPT_RESEARCH_CONFIG']),(root,))
    storage = checked_path(Path(os.environ['POOLADAPT_RESEARCH_STORAGE']),(root,))
    return create_app(partial(create_research_registry,config),storage_path=storage)
