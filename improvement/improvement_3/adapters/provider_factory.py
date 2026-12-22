"""Owner-selected generation provider; never infer fallback from key availability."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .generation_provider import ConfigurableAnswerGenerator

SETTINGS = Path(__file__).resolve().parents[1]/'configs/generation_provider.json'


def selected_provider() -> str:
    """Return the configured provider without creating transports or reading keys."""
    value = os.environ.get('POOLADAPT_GENERATION_PROVIDER',json.loads(SETTINGS.read_text())['provider'])
    if value not in ('groq','gemini'):
        raise ValueError('Unknown configured generation provider')
    return value


def generation_enabled() -> bool:
    """A provider name or credential alone never enables external generation."""
    provider = selected_provider()
    flag = os.environ.get('POOLADAPT_GENERATION_ENABLED')
    return flag == '1' if flag is not None else os.environ.get('POOLADAPT_'+provider.upper()+'_ENABLED') == '1'


def create_selected_generator() -> ConfigurableAnswerGenerator | None:
    """Construct only the chosen adapter; no automatic provider/model switching."""
    if not generation_enabled():
        return None
    provider = selected_provider()
    if provider == 'groq':
        from .groq import GroqConfig,create_groq_generator
        return create_groq_generator(config=GroqConfig(enabled=True,
            limits_acknowledged=os.environ.get('POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED') == '1'))
    from .gemini import GeminiConfig,create_gemini_generator
    return create_gemini_generator(config=GeminiConfig(enabled=True,
        limits_acknowledged=os.environ.get('POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED') == '1'))
