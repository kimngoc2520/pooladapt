"""Model-switch guards, tariff identity and one authorized mocked Gemini 3.6 run."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from ..adapters import gemini
from .test_gemini import configured, execute, native_response


def test_active_identity_tariff_reservation_and_deadlines():
    """Check the new model/tariff and reservation against the approved scope."""
    raw,rates = gemini.pricing_metadata()
    assert raw and rates['model'] == gemini.MODEL == 'gemini-3.6-flash'
    assert rates['input_per_million'] == '0.75'
    assert rates['output_per_million_including_thinking'] == '3.75'
    assert gemini.generation_reservation() == '0.00609'
    config = gemini.GeminiConfig()
    assert config.timeout_seconds == 120
    assert 'gemini_3_6_recovery_1' in str(config.ledger_path)
    assert gemini.create_gemini_generator().config.timeout_seconds == 130


def test_tariff_for_old_model_is_rejected(tmp_path,monkeypatch):
    """A mismatched tariff must fail before any HTTP dispatch."""
    _,rates = gemini.pricing_metadata();rates['model'] = 'gemini-3.8-flash'
    path = tmp_path/'wrong.json';path.write_text(json.dumps(rates))
    monkeypatch.setattr(gemini,'PRICING_PATH',path)
    with pytest.raises(ValueError,match='identity/date mismatch'):
        gemini.create_gemini_generator()


def test_old_model_response_cannot_substitute(tmp_path,monkeypatch):
    """Preserve fixed served-model validation after the switch."""
    def old(raw):
        raw['modelVersion'] = 'gemini-3.8-flash'
        return raw
    gen,seen,_ = configured(tmp_path,monkeypatch,transform=old)
    result = execute(gen)
    assert result.error_code == 'MODEL_IDENTITY_MISMATCH' and result.answer is None
    assert len(seen) == 2


def test_new_scope_api_flow_preserves_both_historical_attempts(tmp_path,monkeypatch):
    """Exercise the full new runner with mocked HTTP and a separate allowance."""
    from . import gemini_36_smoke as runner
    from . import gemini_smoke as smoke
    original = tmp_path/'historical';original.mkdir()
    for name in runner.HISTORY:
        target = original/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((runner.ORIGINAL/name).read_bytes())
    before = {p:p.read_bytes() for p in original.rglob('*') if p.is_file()}
    output = tmp_path/'gemini_3_6_recovery_1';output.mkdir()
    monkeypatch.setattr(runner,'ORIGINAL',original)
    monkeypatch.setattr(runner,'OUT',output)
    scope = runner.prepare()
    assert scope['generation_body']['generationConfig']['thinkingConfig']['thinkingLevel'] == 'LOW'
    assert scope['scope']['counting_calls_max'] == scope['scope']['generation_attempts_max'] == 1
    (output/'approval_request.json').write_text(json.dumps(scope))
    gemini.SmokeLedger(output/'smoke_ledger.json').initialize()
    assert json.loads((output/'smoke_ledger.json').read_text())['counting_attempts'] == 0
    for key in ('POOLADAPT_GEMINI_ENABLED','POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED'):
        monkeypatch.setenv(key,'1')
    monkeypatch.setenv(gemini.KEY_ENV,'OFFLINE_AUTH_SENTINEL_NOT_A_REAL_CREDENTIAL')
    seen = []
    def handler(request):
        seen.append(request.url.path)
        assert 'gemini-3.6-flash:' in request.url.path
        return httpx.Response(200,json={'totalTokens':647} if request.url.path.endswith(':countTokens')
                              else native_response(json.loads(request.content)))
    def factory(**kwargs):
        return gemini.create_gemini_generator(config=kwargs['config'],http_transport=httpx.MockTransport(handler))
    monkeypatch.setattr(smoke,'create_gemini_generator',factory)
    assert runner.execute() == 0 and len(seen) == 2
    artifact = json.loads((output/'real_provider_smoke.json').read_text())
    assert artifact['answer']['generation']['accounting']['model_version'] == 'gemini-3.6-flash'
    assert artifact['answer']['usage']['remaining_duration_ms'] > 120000
    assert all(p.read_bytes() == value for p,value in before.items())
    saved = (output/'real_provider_smoke.json').read_bytes()
    with pytest.raises(ValueError,match='never overwrite or retry'):
        runner.execute()
    assert len(seen) == 2 and (output/'real_provider_smoke.json').read_bytes() == saved
