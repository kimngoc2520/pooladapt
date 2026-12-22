"""Convenience launcher for the verified available local Python environment."""
from __future__ import annotations
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.append(str(ROOT/'.venv/Lib/site-packages'))


def main() -> None:
    """Route explicit local-only commands; approval never executes cloud work."""
    command=sys.argv[1] if len(sys.argv)>1 else 'help'; args=sys.argv[2:]
    if command=='test':
        import pytest
        from improvement.pooladapt_router.fiqa.common import atomic
        class Results:
            """Persist observed test counts, not a hand-written success claim."""
            def __init__(self) -> None: self.passed=0; self.failed=0; self.skipped=0
            def pytest_runtest_logreport(self,report: object) -> None:
                if report.when=='call' and report.passed: self.passed+=1
                if report.failed: self.failed+=1
                if report.skipped: self.skipped+=1
        results=Results()
        result=pytest.main([str(ROOT/'improvement/pooladapt_router/fiqa/tests'),'-q','-p','no:cacheprovider',*args],plugins=[results])
        atomic(ROOT/'results/pooladapt_router/fiqa/f1/test_results.json',dict(passed=results.passed,failed=results.failed,skipped=results.skipped,exit_code=int(result),scope='Bounded local synthetic fixtures and packaging checks only; native Kaggle unexecuted',command=' '.join(sys.argv)))
        raise SystemExit(result)
    modules={'audit':'audit','package':'package','validate-package':'validate_package','approve':'approve','import':'import_fiqa_router_output','report':'report'}
    if command not in modules: raise SystemExit('Commands: '+', '.join(['test',*modules]))
    sys.argv=[sys.argv[0],*args]
    runpy.run_module('improvement.pooladapt_router.fiqa.'+modules[command],run_name='__main__')
    if command=='audit':
        from improvement.pooladapt_router.fiqa.audit import run
        run()


if __name__=='__main__': main()
