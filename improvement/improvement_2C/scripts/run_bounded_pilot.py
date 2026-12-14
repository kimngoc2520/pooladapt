"""Run focused tests then the one registered TRAIN-only pilot in one process."""
from __future__ import annotations
import contextlib
import io
import unittest
from datetime import datetime,timezone
from pilot_core import *


def main() -> int:
    """Test before fitting, freeze implementation, execute once and stop at 2C.4."""
    check_freeze()
    buffer=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(BASE/'tests'),pattern='test_pilot.py')
    result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite)
    print(buffer.getvalue(),flush=True)
    write_json(OUT/'2c_3/focused_test_results.json',{'status':'PASSED' if result.wasSuccessful() else 'FAILED','tests_run':result.testsRun,'output':buffer.getvalue()})
    if not result.wasSuccessful(): return 1
    freeze=OUT/'2c_3/implementation_freeze.json'
    require(not freeze.exists(),'Implementation already frozen; no unregistered repeated run')
    write_json(freeze,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'training_outcomes_observed':False,
        'sources':[fingerprint(BASE/'scripts'/name) for name in ('pilot_core.py','train_pilot.py','evaluate_pilot.py','run_bounded_pilot.py')],
        'tests':fingerprint(BASE/'tests/test_pilot.py'),'config':fingerprint(CONFIG_PATH)})
    from train_pilot import main as train
    from evaluate_pilot import main as evaluate
    train()
    evaluate()
    check_freeze()
    return 0

if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        write_json(OUT/'2c_4/pilot_failure.json',{'decision':'PROTOCOL_OR_ARTIFACT_FAILURE','blocker':str(exc)})
        raise
