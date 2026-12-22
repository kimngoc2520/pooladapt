"""Run frozen joint comparison families over completed authorized local exports."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from ..kaggle.cohort_results import combine


def main() -> None:
    """No query text, qrel reads, model calls, policy fitting or cloud execution."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import psutil
    if psutil.virtual_memory().available<1536*1024**2:raise ValueError('JOINT_ANALYSIS_REQUIRES_1_5_GIB_AVAILABLE_RAM')
    print(json.dumps(combine(a.evaluation,a.output),indent=2))


if __name__=='__main__':main()
