"""Bounded AG5.3A inventory: corpus/cache bytes and CE namespace metadata only."""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .research_resources import (ResearchSpec,ResourceError,checked_path,corpus_only,
    file_hash,read_json,verified_inputs,verify_model,create_research_registry)


def discover_cache_candidates(workspace: Path) -> dict[str, Any]:
    """Bounded filename-only search in approved legacy roots; never read scores."""
    roots = [workspace/'data/scifact',workspace/'results/phase1',workspace/'results/phase2']
    found = [];visited = 0;truncated = False
    for root in roots:
        for directory,dirs,files in os.walk(root,followlinks=False):
            current = Path(directory)
            dirs[:] = [name for name in dirs if name not in ('queries','qrels','__pycache__')
                and not (current/name).is_symlink() and len((current/name).relative_to(root).parts)<=6]
            for name in files:
                visited += 1
                if visited > 10000:
                    truncated = True;break
                if 'embedding' in name.lower() or ('dense' in name.lower() and name.endswith('.json')):
                    path = checked_path(current/name,(workspace,))
                    found.append({'path':str(path),'status':'UNVERIFIED_CANDIDATE_METADATA_REQUIRED'})
            if truncated:break
        if truncated:break
    return {'roots':[str(root) for root in roots],'visited_file_names':visited,
            'truncated':truncated,'candidates':found,'contents_opened':False}


def ce_namespace_only(path: Path) -> dict[str, Any]:
    """Read only metadata.id=1; deny all access to scores/query tables and writes."""
    allowed = {sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ}
    def authorize(action: int, table: str | None, column: str | None, db: str | None, trigger: str | None) -> int:
        if action not in allowed or (action == sqlite3.SQLITE_READ and table != 'metadata'):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    connection = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        connection.set_authorizer(authorize)
        row = connection.execute('SELECT value FROM metadata WHERE id=1').fetchone()
        if row is None or len(row[0]) > 1024 * 1024:
            raise ResourceError('CE_NAMESPACE_UNAVAILABLE')
        value = json.loads(row[0])
        return {key:value[key] for key in ('dataset','corpus_sha256','model','preprocessing','scope') if key in value}
    finally:
        connection.close()


def inventory(workspace: Path, output: Path) -> dict[str, Any]:
    """Inventory only this checkout and exact pinned model locations from its config."""
    root = workspace.resolve();output = checked_path(output,(root,))
    if any((output/name).exists() for name in ('resource_registration.json','resource_inventory.json')):
        raise ResourceError('INVENTORY_OUTPUT_ALREADY_EXISTS')
    preparation = read_json(root/'improvement/improvement_2/cross_domain/configs/fiqa_preparation.yaml')
    lock = read_json(root/'results/cross_domain/fiqa_task_a_release/model_lock.json')
    final = read_json(root/'results/cross_domain/fiqa_task_a_release/manifest.json')
    kaggle = read_json(root/'results/cross_domain/fiqa_task_a_release/kaggle/manifest.json')
    models = {}
    for label in ('dense','cross_encoder'):
        recorded = lock['models'][label]['identity']
        models[label] = {'model_id':recorded['model_id'],
            'local_snapshot':preparation[label]['local_snapshot'],
            'revision':recorded['local_snapshot_directory_revision'],'files':recorded['files']}
    # Hugging Face snapshots may symlink to blobs inside the same model repo.
    model_roots = tuple(Path(value['local_snapshot']).parents[1] for value in models.values())
    model_status = {}
    for label,model in models.items():
        try:
            verify_model(model,model_roots);status = 'VERIFIED_LOCAL_IDENTITY'
        except (ResourceError,FileNotFoundError) as error:
            status = str(error) if isinstance(error,ResourceError) else 'MODEL_SNAPSHOT_UNAVAILABLE'
        model_status[label] = {'status':status,**model}
    records = {};declarations = [];preserved = {}
    for dataset in ('scifact','fiqa'):
        path = checked_path(root/'data'/dataset/'corpus.jsonl',(root,))
        try:
            info,ids,_ = corpus_only(path)
        except (FileNotFoundError,ResourceError,ValueError) as error:
            records[dataset] = {'corpus_path':str(path),
                'corpus_status':'UNAVAILABLE' if isinstance(error,FileNotFoundError) else 'INCOMPATIBLE',
                'initialized':False,'operational':False,'reason':'CORPUS_ADMISSION_FAILED'}
            continue
        preserved[str(path)] = file_hash(path)
        cache = root/final['cache_path'].replace('\\','/') if dataset=='fiqa' else None
        # Explicit reviewed roots only: no worktree discovery or query/qrel scanning.
        spec = ResearchSpec(dataset,root,path,info['sha256'],info['document_order_sha256'],len(ids),cache,
                            models['dense'],models['cross_encoder'],model_roots,
                            bm25_required_ram_bytes=kaggle['bm25']['estimated_index_bytes'] if dataset=='fiqa' else None)
        try:
            _,vectors,_ = verified_inputs(spec)
            dense = {'status':'VERIFIED','shape':list(vectors.shape),'dtype':str(vectors.dtype),
                     'read_only':not vectors.flags.writeable,'max_seq_length':256,
                     'normalization':'L2; all rows checked in blocks of 512'}
            del vectors
        except (ResourceError,FileNotFoundError) as error:
            reason = str(error) if isinstance(error,ResourceError) else 'RESOURCE_FILE_UNAVAILABLE'
            dense = {'status':'UNAVAILABLE' if reason.endswith('UNAVAILABLE') else 'INCOMPATIBLE','reason':reason}
        if cache is not None:
            for name in ('metadata.json','document_ids.json','embeddings.npy','transfer_provenance.json'):
                p = checked_path(cache/name,(root,))
                if p.is_file():preserved[str(p)] = file_hash(p)
        records[dataset] = {'corpus_path':str(path),'corpus_status':'VERIFIED_LOCAL_CORPUS_ONLY',**info,
            'dense_cache_path':str(cache) if cache else None,'dense':dense,
            'bm25':{'status':'UNAVAILABLE','reason':'No persisted supported index; no index constructed',
                    'memory_requirement':'Full-corpus BM25 and model overhead must be provisioned before AG5.3B',
                    'estimated_index_bytes':spec.bm25_required_ram_bytes,
                    'estimate_provenance':'Reviewed Task A Kaggle manifest, not a new local measurement',
                    'note':'Index estimate excludes full process/model/corpus memory; earlier local zero meant not measured'},
            'registration':'registered','initialized':False,'operational':False,
            'provenance_limits':['Original corpus download revision not established',
                                 'Historical SciFact-to-pinned-model weight linkage not established']}
        declaration = asdict(spec)
        declaration.pop('workspace')
        declaration['corpus_path'] = str(path);declaration['dense_cache'] = str(cache) if cache else None
        declaration['model_roots'] = [str(p) for p in model_roots]
        declarations.append(declaration)
    namespaces = []
    ce_root = checked_path(root/'results/cross_domain/fiqa_cache/cross_encoder',(root,))
    for path in sorted(ce_root.glob('*.sqlite3')):
        path = checked_path(path,(root,))
        before = (path.stat().st_size,path.stat().st_mtime_ns)
        try:
            metadata = ce_namespace_only(path)
            model = metadata.get('model',{})
            compatible = (metadata.get('corpus_sha256')==records.get('fiqa',{}).get('sha256')
                and metadata.get('dataset')=='fiqa'
                and model.get('model_id')==models['cross_encoder']['model_id']
                and model.get('local_snapshot_directory_revision')==models['cross_encoder']['revision']
                and model.get('files')==models['cross_encoder']['files']
                and metadata.get('preprocessing')=={'document_text':preparation['cross_encoder']['document_text'],
                                                        'max_length':spec.ce_max_length})
            namespaces.append({'path':str(path),'status':'METADATA_IDENTITY_MATCH' if compatible else 'INCOMPATIBLE_NAMESPACE',
                'metadata':metadata,'scores_accessed':False,'attached_to_runtime':False,
                'reason':'Research/evaluation score rows excluded from resource registration'})
        except (ResourceError,sqlite3.DatabaseError,ValueError):
            namespaces.append({'path':str(path),'status':'NAMESPACE_UNAVAILABLE','scores_accessed':False})
        assert (path.stat().st_size,path.stat().st_mtime_ns)==before
    output.mkdir(parents=True,exist_ok=True)
    config = {'workspace':str(root),'corpora':declarations}
    config_path = output/'resource_registration.json'
    with config_path.open('x',encoding='utf-8') as handle:json.dump(config,handle,indent=2)
    registry = create_research_registry(config_path,expected_workspace=root)
    result = {'date_client':'2026-12-14','scope':'AG5.3A corpus-only and namespace metadata; no model loading/inference',
        'resources':records,'pinned_models':model_status,'ce_namespaces':namespaces,
        'cache_candidate_discovery':discover_cache_candidates(root),
        'scifact_ce_namespace':{'status':'UNAVAILABLE','reason':'No approved query-independent namespace supplied; historical score files not opened'},
        'cache_discovery_limits':'FiQA reviewed Task A cache; SciFact compatible cache not found in reviewed resource declarations; no broad disk/worktree scan',
        'registry_readiness':registry.resource_readiness(),'source_preservation_sha256':preserved,
        'model_inference_calls':0,'embedding_regeneration_calls':0,'bm25_builds':0,'query_or_qrel_files_opened':0,
        'external_calls':0,'operational_resources':[]}
    with (output/'resource_inventory.json').open('x',encoding='utf-8') as handle:json.dump(result,handle,indent=2)
    return result


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[3]
    result = inventory(root,root/'results/improvement_3/ag5/ag5_3a')
    print(json.dumps({key:{'corpus':row['documents'],'dense':row['dense'],'operational':False}
                      for key,row in result['resources'].items()},indent=2))
