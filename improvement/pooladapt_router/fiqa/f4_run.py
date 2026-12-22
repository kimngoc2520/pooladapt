"""F4 training launcher that validates the recorded environment before resume."""
from __future__ import annotations
from pathlib import Path
import sys
import importlib.metadata
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from improvement.pooladapt_router.fiqa.f4_common import OUT,read,require


def main() -> None:
    """Prevent checkpoint reuse after dependency drift; leave frozen sources intact."""
    recorded=OUT/'shared/environment_versions.json'
    if recorded.exists():
        versions=read(recorded)['packages']
        changed={name:dict(expected=version,actual=importlib.metadata.version(name)) for name,version in versions.items() if importlib.metadata.version(name)!=version}
        require(not changed,'F4 environment changed; restore exact recorded versions before resuming: '+str(changed))
    from improvement.pooladapt_router.fiqa.f4_train import train
    train()


if __name__=='__main__':main()
