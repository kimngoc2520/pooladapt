"""Dedicated PoolAdapt Modal app. Deploy only through the preflight launcher."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import modal

APP_NAME = 'pooladapt-api'
ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT/'results/improvement_3/ag5/ag5_3b_modal/transfer/transfer_manifest.json'
MANIFEST_SHA256 = os.environ.get('POOLADAPT_RESOURCE_MANIFEST_SHA256') or hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def source_files(root: Path) -> list[Path]:
    """Allowlist executable application modules; no research artifact directories."""
    names = {'src/data/loader.py', 'src/data/split.py', 'src/baselines/pace_ef.py',
             'src/baselines/sage_slo.py', 'src/baselines/fixed_prefix.py', 'src/baselines/full_rerank.py', 'src/baselines/random_selection.py',
             'src/evaluation/phase2_inputs.py', 'src/evaluation/retrieval_metrics.py',
             'src/pooladapt/features.py', 'src/pooladapt/selector.py', 'src/retrieval/bm25.py', 'src/retrieval/dense.py',
             'src/retrieval/rrf.py', 'src/reranking/cross_encoder.py',
             'improvement/improvement_2/cross_domain/scripts/run_cross_domain.py',
             'improvement/improvement_2/scripts/protocol.py', 'improvement/improvement_2/scripts/shared_helpers.py',
             'improvement/improvement_2/configs/query_level_schema.yaml',
             'improvement/improvement_3/resources/bm25_owner.py',
             'improvement/improvement_3/resources/scifact_transfer.py',
             'improvement/improvement_3/resources/scifact_portable.py'}
    names.update({'improvement/pooladapt_router/src/strategies.py',
                  'improvement/pooladapt_router/src/cache_adapter.py',
                  'improvement/pooladapt_router/src/io.py'})
    names.add('improvement/improvement_3/configs/ag5_4_protocol.json')
    names.add('improvement/improvement_3/configs/ag5_4b_auto_policy.json')
    names.add('improvement/improvement_3/configs/ag5_4b_evaluation.json')
    names.add('improvement/improvement_3/configs/ag5_5_execution.json')
    names.add('improvement/improvement_3/docs/ag5_4_protocol_freeze.md')
    names.add('improvement/improvement_3/monitoring/001_neon.sql')
    names.update(p.relative_to(root).as_posix() for p in (root/'improvement/improvement_3/configs').glob('*groq*.json'))
    names.update({'results/improvement_3/f6/manifest.json', 'results/improvement_3/f6/dashboard_aggregates.json',
        'results/improvement_3/f6/statistical_results.csv', 'results/pooladapt_router/fiqa/f5/final/manifest.json',
        'results/pooladapt_router/fiqa/f5/final/statistical_results.csv',
        'results/pooladapt_router/fiqa/f5/final/ablation_diagnostics.csv'})
    for directory in ('adapters', 'agent', 'api', 'monitoring', 'cloud', 'evaluation'):
        names.update(p.relative_to(root).as_posix() for p in (root/'improvement/improvement_3'/directory).glob('*.py'))
    names.discard('improvement/improvement_3/evaluation/f6.py')  # offline evaluator is not runtime source
    names.update(p.relative_to(root).as_posix() for p in (root/'improvement/improvement_3/schemas').glob('*.json'))
    for name in tuple(names):
        for parent in (root/name).parents:
            if parent == root:
                break
            if (parent/'__init__.py').is_file():
                names.add((parent/'__init__.py').relative_to(root).as_posix())
    return [root/name for name in sorted(names)]


SOURCE_SHA256 = hashlib.sha256(json.dumps({p.relative_to(ROOT).as_posix():
    hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files(ROOT)},sort_keys=True).encode()).hexdigest()

image = (modal.Image.debian_slim(python_version='3.11')
    .pip_install('torch==2.7.1', 'sentence-transformers==5.1.2', 'transformers==4.57.3',
                 'numpy==2.2.6', 'rank-bm25==0.2.2', 'psutil==7.1.3', 'fastapi==0.123.5',
                 'pydantic==2.12.5', 'scipy==1.16.3', 'scikit-learn==1.7.2', 'pyyaml==6.0.3', 'httpx==0.28.1',
                 'psycopg[binary]==3.3.3')
    .env({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
          'POOLADAPT_RESOURCE_MANIFEST_SHA256': MANIFEST_SHA256,
          'POOLADAPT_SOURCE_SHA256': SOURCE_SHA256,
          'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false'})
    .workdir('/app'))
# The receipt is sanitized metadata, bound to these exact code/resources. No credential enters the image.
if os.environ.get('POOLADAPT_LIVE_APPROVAL_JSON'):
    os.environ['POOLADAPT_SOURCE_SHA256'] = SOURCE_SHA256
    os.environ['POOLADAPT_RESOURCE_MANIFEST_SHA256'] = MANIFEST_SHA256
    from .preflight import live_approval
    live_approval()
    from .preflight import user_limits
    image = image.env({'POOLADAPT_LIVE_APPROVAL_JSON': os.environ['POOLADAPT_LIVE_APPROVAL_JSON'],
        'POOLADAPT_NORMAL_OPERATION': '1', 'POOLADAPT_USER_LIMITS_JSON': json.dumps(user_limits())})

# Deferred source mounts must follow every image build/configuration step.
for source in source_files(ROOT):
    image = image.add_local_file(source, '/app/'+source.relative_to(ROOT).as_posix())


app = modal.App(APP_NAME)
resources = modal.Volume.from_name('pooladapt-resources', environment_name='main',
                                   create_if_missing=False).with_mount_options(read_only=True)
runtime = modal.Volume.from_name('pooladapt-runtime', environment_name='main', create_if_missing=False)


@app.function(image=image, gpu='T4', cpu=(2, 2), memory=(8192, 8192), region='us-east',
              volumes={'/resources': resources, '/runtime': runtime},
              min_containers=0, max_containers=1, buffer_containers=0,
              scaledown_window=60, timeout=180, startup_timeout=180,
              include_source=False,
              secrets=[modal.Secret.from_name('pooladapt-groq', environment_name='main',
                       required_keys=['POOLADAPT_GROQ_API_KEY']),
                       modal.Secret.from_name('pooladapt-neon', environment_name='main',
                       required_keys=['POOLADAPT_DATABASE_URL'])])
@modal.concurrent(max_inputs=1)
@modal.asgi_app(requires_proxy_auth=True)
def backend():
    """Protected ASGI endpoint; only this backend receives the dedicated Groq Secret."""
    from improvement.improvement_3.cloud.runtime import create_cloud_app
    return create_cloud_app(Path('/resources'), Path('/runtime'), runtime.commit, require_neon=True)


@app.function(image=image, cpu=(0.25, 0.25), memory=512, region='us-east',
              min_containers=0, max_containers=1, scaledown_window=30,
              timeout=60, include_source=False,
              secrets=[modal.Secret.from_name('pooladapt-neon', environment_name='main',
                       required_keys=['POOLADAPT_DATABASE_URL'])])
@modal.concurrent(max_inputs=1)
@modal.asgi_app(requires_proxy_auth=True)
def history():
    """Authenticated CPU-only history in the same app; no volumes or neural models."""
    from improvement.improvement_3.cloud.runtime import create_history_app
    return create_history_app()
