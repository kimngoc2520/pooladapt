"""Run only synthetic R1 tests using existing numerical packages."""
from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT)); sys.path.append(str(ROOT/'.venv/Lib/site-packages'))
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
sys.dont_write_bytecode=True

if __name__=='__main__':
    import argparse
    import pytest
    p=argparse.ArgumentParser(); p.add_argument('--output-dir',type=Path,default=ROOT/'results/pooladapt_router/r1')
    args=p.parse_args(); out=args.output_dir.resolve()
    if not out.is_relative_to(ROOT/'results/pooladapt_router'):
        raise ValueError('Output outside Router research')
    out.mkdir(parents=True,exist_ok=True)
    raise SystemExit(pytest.main([str(ROOT/'improvement/pooladapt_router/tests'),'-q','-p','no:cacheprovider',f'--junitxml={out / "tests.xml"}']))
