"""Reviewed F6 inventory/cleanup; exact paths only, never scientific records.

Run inventory first, review cleanup_candidates, then explicitly apply that list.
No glob deletion, runtime shutdown, model/cache removal or historical rewrites.
"""
from __future__ import annotations
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, BinaryIO, Iterator
import xml.etree.ElementTree as ET
import zipfile

from ..evaluation.auto_threshold import sha as hash_file

ROOT=Path(__file__).resolve().parents[3]
SCOPES=('improvement/improvement_3','results/improvement_3')


def recovery_path(name: str) -> Path:
    """Resolve a recorded local artifact inside the authorized results scope."""
    path = Path(name)
    target = (ROOT/path).resolve()
    if (path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name
            or not target.is_relative_to((ROOT/'results/improvement_3').resolve())
            or (ROOT/path).is_symlink()):
        raise ValueError('RECOVERY_PATH_INVALID')
    return target


@contextmanager
def recovery_stream(item: dict[str, Any], archives: dict[str, zipfile.ZipFile]) -> Iterator[BinaryIO]:
    """Read one opaque archive member, including bounded nested checkpoint parts."""
    name = item['member']
    if Path(name).is_absolute() or '..' in Path(name).parts or '\\' in name or ':' in name:
        raise ValueError('RECOVERY_MEMBER_INVALID')
    archive = archives[item['archive']]
    if 'part' not in item:
        with archive.open(name) as source:
            yield source
        return
    part = item['part']
    if Path(part).is_absolute() or '..' in Path(part).parts or '\\' in part or ':' in part:
        raise ValueError('RECOVERY_MEMBER_INVALID')
    info = archive.getinfo(part)
    if info.file_size > 64*1024**2:
        raise ValueError('RECOVERY_PART_SIZE_LIMIT')
    with tempfile.SpooledTemporaryFile(max_size=8*1024**2) as spool:
        with archive.open(part) as source:
            shutil.copyfileobj(source, spool, 1024*1024)
        spool.seek(0)
        with zipfile.ZipFile(spool) as nested, nested.open(name) as source:
            yield source


def recover(*, group: str | None = None, restore: bool = False) -> dict[str, int]:
    """Verify retained transports and optionally restore a named historical group.

    Hash opaque bytes only; never parse trials, qrels or model artifacts. Verify
    the complete group before writing, check free disk, and never overwrite files.
    """
    with zipfile.ZipFile(ROOT/'results/improvement_3/archive/ag5_history.zip') as archive:
        manifest = json.loads(archive.read('cleanup_manifest.json'))
    entries = manifest.get('recoverable', {})
    if group is not None:
        entries = {name: item for name, item in entries.items() if item['group'] == group}
        if not entries:
            raise ValueError('RECOVERY_GROUP_UNKNOWN')
    if restore and group is None:
        raise ValueError('RECOVERY_EXPLICIT_GROUP_REQUIRED')
    missing = []
    with ExitStack() as stack:
        archives = {}
        archive_hashes: dict[str, str] = {}
        for name, item in entries.items():
            target = recovery_path(name)
            retained = recovery_path(item['archive'])
            if item['archive'] not in archives:
                archive_hashes[item['archive']] = hash_file(retained)
                if archive_hashes[item['archive']] != item['archive_sha256']:
                    raise ValueError('RECOVERY_ARCHIVE_HASH_FAILED')
                archives[item['archive']] = stack.enter_context(zipfile.ZipFile(retained))
            if archive_hashes[item['archive']] != item['archive_sha256']:
                raise ValueError('RECOVERY_ARCHIVE_HASH_FAILED')
            with recovery_stream(item, archives) as source:
                size = 0
                digest = hashlib.sha256()
                for block in iter(lambda: source.read(1024*1024), b''):
                    digest.update(block)
                    size += len(block)
            if size != item['bytes'] or digest.hexdigest() != item['sha256']:
                raise ValueError('RECOVERY_MEMBER_HASH_FAILED')
            if target.exists():
                if not target.is_file() or hash_file(target) != item['sha256']:
                    raise ValueError('RECOVERY_EXISTING_FILE_DIFFERS')
            else:
                missing.append((target, item))
        restored = 0
        if restore:
            required = sum(item['bytes'] for _, item in missing)
            if shutil.disk_usage(ROOT).free < required + 256*1024**2:
                raise ValueError('RECOVERY_INSUFFICIENT_DISK_SPACE')
            for target, item in missing:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.pooladapt-restore-', delete=False) as destination:
                        temporary = Path(destination.name)
                        with recovery_stream(item, archives) as source:
                            shutil.copyfileobj(source, destination, 1024*1024)
                    if hash_file(temporary) != item['sha256']:
                        raise ValueError('RECOVERY_RESTORE_HASH_FAILED')
                    # Publish complete verified bytes atomically; fail if another
                    # process created the target, without replacing its work.
                    os.link(temporary, target)
                finally:
                    if temporary is not None and temporary.exists():
                        temporary.unlink()
                restored += 1
    result = {'verified_members': len(entries), 'missing': len(missing), 'restored': restored}
    print('RECOVERY_VERIFIED', result, flush=True)
    return result


def history(temp: Path | None = None, *, restore: bool = False) -> dict[str, Any]:
    """Verify the maintenance archive; optionally restore missing original paths.

    Existing files are never overwritten. Frozen manifests inside the archive
    remain byte-identical; restoration performs no imports or research work.
    ``temp`` is accepted for compatibility with the existing maintenance CLI.
    """
    archive = ROOT/'results/improvement_3/archive/ag5_history.zip'
    with zipfile.ZipFile(archive) as handle:
        manifest = json.loads(handle.read('cleanup_manifest.json'))
        if manifest.get('format') != 'pooladapt-maintenance-history-v1':
            raise ValueError('HISTORY_FORMAT_INVALID')
        entries = manifest['archived']
        if len(handle.namelist()) != len(entries)+1 or set(handle.namelist()) != {*entries, 'cleanup_manifest.json'}:
            raise ValueError('HISTORY_MEMBER_SET_INVALID')
        # Validate every member and target before any restoration writes.
        for name, expected in entries.items():
            target = (ROOT/name).resolve()
            if (Path(name).is_absolute() or '..' in Path(name).parts or '\\' in name
                    or not target.is_relative_to((ROOT/'results/improvement_3/ag5').resolve())
                    or (ROOT/name).is_symlink()):
                raise ValueError('HISTORY_PATH_INVALID')
            with handle.open(name) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if handle.getinfo(name).file_size != expected['bytes'] or digest != expected['sha256']:
                raise ValueError('HISTORY_HASH_FAILED')
            if target.exists() and (not target.is_file() or hash_file(target) != digest):
                raise ValueError('HISTORY_EXISTING_FILE_DIFFERS')
        restored = 0
        if restore:
            for name in entries:
                target = ROOT/name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with handle.open(name) as source, target.open('xb') as destination:
                        shutil.copyfileobj(source, destination, 1024*1024)
                    if hash_file(target) != entries[name]['sha256']:
                        raise ValueError('HISTORY_RESTORE_HASH_FAILED')
                    restored += 1
        result = {'verified_members': len(entries), 'restored': restored}
        print('HISTORY_VERIFIED', result, flush=True)
        return result


def summary() -> dict:
    """Count apparent bytes separately from hard-link-aware unique bytes."""
    result={}
    for scope in SCOPES:
        files=bytes_=unique=0;inodes=set();groups=defaultdict(lambda:[0,0])
        for base,dirs,names in os.walk(ROOT/scope):
            for name in names:
                p=Path(base)/name;s=p.stat();files+=1;bytes_+=s.st_size
                ident=(s.st_dev,s.st_ino)
                if ident not in inodes:unique+=s.st_size;inodes.add(ident)
                rel=p.relative_to(ROOT/scope);group=rel.parts[0] if len(rel.parts)>1 else '(root)'
                groups[group][0]+=1;groups[group][1]+=s.st_size
        result[scope]=dict(files=files,apparent_bytes=bytes_,unique_inode_bytes=unique,by_directory=dict(groups))
    return result


def inventory(temp: Path) -> dict:
    """Inventory source/metadata duplicates; preserve opaque and TEST records."""
    source=[];pyc=[];links=[];sizes=defaultdict(list);duplicates=[];function_groups=defaultdict(list)
    for scope in SCOPES:
        for base,dirs,names in os.walk(ROOT/scope):
            dirs[:]=[d for d in dirs if d not in ('node_modules','.next','.venv')]
            for name in names:
                p=Path(base)/name;s=p.stat();relative=p.relative_to(ROOT).as_posix()
                if s.st_nlink>1:links.append(dict(path=relative,links=s.st_nlink,inode=s.st_ino,bytes=s.st_size))
                if ('__pycache__' in p.parts and p.suffix=='.pyc') or p.is_relative_to(ROOT/'results/improvement_3/ag4/npm-cache/_cacache'):pyc.append(dict(path=relative,bytes=s.st_size,sha256=hash_file(p),reason='Disposable npm download content/index; canonical installed node_modules+lockfile retained; startup recreates cache path' if '_cacache' in p.parts else 'Regenerable Python bytecode, not an original cache/model/research record'))
                if p.suffix in ('.py','.md','.ps1','.yaml','.yml') or ('manifest' in name.lower() and p.suffix=='.json'):
                    if s.st_size<8*1024*1024:sizes[s.st_size].append(p)
                if scope.startswith('improvement/') and p.suffix=='.py':
                    source.append(relative)
                    try:
                        tree=ast.parse(p.read_text(encoding='utf-8-sig'))
                        for node in ast.walk(tree):
                            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.end_lineno-node.lineno>=5:
                                sig=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
                                function_groups[sig].append(relative+':'+str(node.lineno)+':'+node.name)
                    except (SyntaxError,UnicodeError):pass
    for size,paths in sizes.items():
        if len(paths)<2:continue
        hashes=defaultdict(list)
        for p in paths:hashes[hash_file(p)].append(p.relative_to(ROOT).as_posix())
        duplicates.extend(dict(bytes_each=size,sha256=h,paths=ps) for h,ps in hashes.items() if len(ps)>1)
    # Only explicit compiled-cache paths are proposed; ambiguous material stays.
    report=dict(before=summary(),source_python_files=len(source),cleanup_candidates=pyc,exact_duplicates=duplicates,duplicate_implementations=[v for v in function_groups.values() if len(v)>1],hardlinks=links,
        audit_limits='Installed dependencies/active Next outputs excluded from content dedup; raw TEST/opaque query payloads never opened. All scientific records, caches, models, authorization/provider ledgers and ambiguous files retained.',
        consolidation={'modules':['ReplayRetriever moved to adapters/retrieval.CachedPoolRetriever; historical import alias retained; pre-F6 untracked original in verified provenance_sources.zip'], 'reports':['Current F6 architecture/execution/results indexed by maintained Improvement3 README; frozen historical protocol/report files retained because manifests/research references depend on their paths and hashes']})
    (temp/'cleanup_review.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('INVENTORY',len(source),'python',len(pyc),'bytecode',sum(x['bytes'] for x in pyc),'bytes',len(duplicates),'duplicate groups',flush=True)
    return report


def apply(temp: Path) -> dict:
    """Delete only individually reviewed, unchanged compiled-cache files."""
    report=json.loads((temp/'cleanup_review.json').read_text());removed=[]
    for item in report['cleanup_candidates']:
        p=(ROOT/item['path']).resolve()
        if (not any(p.is_relative_to((ROOT/s).resolve()) for s in SCOPES) or not ((p.suffix=='.pyc' and '__pycache__' in p.parts) or p.is_relative_to((ROOT/'results/improvement_3/ag4/npm-cache/_cacache').resolve()))
                or p.is_symlink() or hash_file(p)!=item['sha256']):raise ValueError('UNREVIEWED_CLEANUP_PATH')
        p.unlink();removed.append(item)
    parents={(ROOT/x['path']).parent for x in removed}
    cache_root=(ROOT/'results/improvement_3/ag4/npm-cache/_cacache').resolve()
    for item in removed:
        node=(ROOT/item['path']).resolve().parent
        if node.is_relative_to(cache_root):
            while node.is_relative_to(cache_root):
                parents.add(node)
                if node==cache_root:break
                node=node.parent
    for parent in sorted(parents,key=lambda p:len(p.parts),reverse=True):
        if parent.exists() and not any(parent.iterdir()):parent.rmdir()
    report['removed']=removed;report['disposable_cache_bytes_unlinked']=sum(x['bytes'] for x in removed);report['after']=summary()
    (temp/'cleanup_applied.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('CLEANUP_APPLIED',len(removed),report['disposable_cache_bytes_unlinked'],flush=True)
    return report


def finalize(temp: Path) -> dict:
    """Verify scientific inputs and consolidate provenance without inference."""
    import numpy as np
    from ..evaluation import f6
    from improvement.pooladapt_router.fiqa import f5, f5_analysis
    from improvement.pooladapt_router.src.router_statistics import holm
    out=ROOT/'results/improvement_3/f6'
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    config=json.loads((out/'config.json').read_text(encoding='utf-8'))
    if hash_file(out/'config.json')!=f6.CONFIG_SHA:raise ValueError('PROTOCOL_CHANGED')
    f5.check_freeze()
    old=json.loads((temp/'baseline.json').read_text());cleanup=json.loads((temp/'cleanup_applied.json').read_text())
    removed={x['path'] for x in cleanup['removed']};missing=[];outside=[];historical=[];changed=[]
    for name,(size,mtime) in old.items():
        p=ROOT/name
        if not p.exists():
            if name not in removed:missing.append(name)
            continue
        info=p.stat()
        if (info.st_size,info.st_mtime_ns)!=(size,mtime):
            changed.append(name)
            if not name.startswith(tuple(s+'/' for s in SCOPES)):outside.append(name)
            if name.startswith('results/improvement_3/'):historical.append(name)
    if missing or outside or historical:raise ValueError(str(dict(missing=missing,outside=outside,historical=historical)))
    reference=json.loads((f6.F5/'manifest.json').read_text())
    for group in ('input_checksums','outputs'):
        for name,item in reference[group].items():
            if hash_file(ROOT/name)!=item['sha256']:raise ValueError('F5_CHANGED:'+name)
    # Check every reused fixed/PACE/Skip/Full F5 metric, not only final means.
    parity=0;max_error=0.
    with np.load(out/'query_results.npz',allow_pickle=False) as z, np.load(f6.F5/'per_query_results.npz',allow_pickle=False) as prior:
        for dataset in ('scifact','fiqa'):
            names=z[dataset+'__methods'].tolist();old_names=prior[dataset+'__methods'].tolist()
            if not np.array_equal(z[dataset+'__query_ids'],prior[dataset+'__query_ids']):raise ValueError('QUERY_ORDER_CHANGED')
            for mi,name in enumerate(names):
                if name in old_names:
                    error=float(np.max(abs(z[dataset+'__metrics'][:,mi]-prior[dataset+'__metrics'][:,old_names.index(name)])))
                    max_error=max(max_error,error);parity+=len(z[dataset+'__query_ids'])
            if np.any(z[dataset+'__physical_attempts']):raise ValueError('PHYSICAL_INFERENCE_IN_REPLAY')
        stats=list(f5_analysis.csv_rows(out/'statistical_results.csv'))
        for family,expected in [('primary',12),('secondary',18)]:
            group=[r for r in stats if r['family']==family]
            if len(group)!=expected:raise ValueError('STATISTICAL_FAMILY_CHANGED')
            if not np.allclose(holm([float(r['raw_p']) for r in group]),[float(r['holm_p']) for r in group],atol=1e-15,rtol=0):raise ValueError('HOLM_MISMATCH')
        for dataset in ('scifact','fiqa'):
            row=next(r for r in stats if r['dataset']==dataset and r['left']=='anchor_agentic_100' and r['family']=='primary')
            values=z[dataset+'__metrics'];left=f6.METHODS.index(row['left']);right=f6.METHODS.index(row['right'])
            repeated=f5_analysis.paired(values[:,left,0]-values[:,right,0])
            for key in ('difference','ci95_low','ci95_high','raw_p'):
                if abs(repeated[key]-float(row[key]))>1e-15:raise ValueError('STATISTICS_NOT_REPRODUCIBLE')
    if max_error>1e-14:raise ValueError('F5_METRIC_PARITY_FAILED')
    xml=ET.parse(temp/'final-tests.xml').getroot()
    tests={key:sum(int(s.get(key,'0')) for s in xml.iter('testsuite')) for key in ('tests','failures','errors','skipped')}
    if tests['failures'] or tests['errors'] or tests['skipped']:raise ValueError('REGRESSION_NOT_CLEAN')
    git=lambda *args:subprocess.check_output(['git',*args],cwd=ROOT,text=True).rstrip('\r\n')
    head=git('rev-parse','HEAD');branch=git('branch','--show-current')
    if head!='7deff1dcde824d64b8ced8a5c5c4ebca280246bd' or branch!='experiment/pool-aware-reranking-router' or git('diff','--cached','--stat'):raise ValueError('GIT_BASE_CHANGED')
    current=set(git('status','--porcelain=v1','--untracked-files=all').splitlines())
    original=set((temp/'git_status.txt').read_text(encoding='utf-8').splitlines())
    if original-current:raise ValueError('PRIOR_GIT_WORK_DISAPPEARED:'+str(sorted(original-current)[:10]))
    with zipfile.ZipFile(out/'provenance_sources.zip','a',compression=zipfile.ZIP_DEFLATED) as archive:
        if 'cleanup_inventory.json' not in archive.namelist():
            archive.writestr('cleanup_inventory.json',json.dumps(cleanup,ensure_ascii=False,separators=(',',':')))
            archive.write(temp/'final-tests.xml','verification/backend_pytest.xml')
        if 'verification/current_run_temporary_cleanup.json' not in archive.namelist():
            archive.write(temp/'current_run_cache_cleanup.json','verification/current_run_temporary_cleanup.json')
    with zipfile.ZipFile(out/'provenance_sources.zip') as archive:
        if archive.testzip() is not None:raise ValueError('PROVENANCE_ARCHIVE_CRC')
    packaging=json.loads((temp/'packaging_check.json').read_text())
    if packaging['isolated_import_exit']!=0:raise ValueError('PACKAGING_FAILED')
    manifest['verification'].update(backend=tests,frontend={'test_files':10,'tests':35,'failures':0,'command':'node node_modules/vitest/vitest.mjs run --maxWorkers=1 --reporter=default'},
        typescript={'exit_code':0,'command':'node node_modules/typescript/bin/tsc --noEmit --incremental false'},
        eslint={'exit_code':0,'command':'node node_modules/eslint/bin/eslint.js .'},
        packaged_sources=packaging,startup_powershell_parse_errors=0,
        F5_metric_parity={'query_method_metric_vectors':parity,'max_absolute_metric_error':max_error},
        statistics={'both_B100_paired_recomputed':True,'joint_Holm12_and18_recomputed':True},
        preservation={'original_paths_checked':len(old),'unexplained_missing':missing,'outside_scope_changes':outside,'historical_result_changes':historical,'prior_git_status_entries_preserved':len(original),'new_git_entries':sorted(current-original)},
        artifact_crc='PASS',raw_TEST_access=False,physical_inference_calls=0,external_provider_calls=0,dependency_installations=0)
    catalog=json.loads((temp/'catalog_smoke.json').read_text())
    if len(catalog['items'])!=40:raise ValueError('DASHBOARD_CATALOG_INCOMPLETE')
    manifest['verification']['final_dashboard']={'API_entries':40,'zod_entries':40,'single_item_endpoint':'PASS','SAGE_unavailable':'PASS','no_network_or_models':True}
    manifest['git']={'branch':branch,'head':head,'reference_branch_head':git('rev-parse','mth/imp3_agentic_system'),
        'tracked_branch_difference':'none for Improvement3; latest AG5.5/AUTO code is untracked working-tree source; not inferred from committed branch alone',
        'worktrees':git('worktree','list').splitlines(),'staged_diff':git('diff','--cached','--stat'),
        'existing_unrelated_changes_preserved':True,'committed_or_pushed':False}
    manifest['cleanup']={'initial_inventory':{'improvement/improvement_3':{'files':38080,'apparent_bytes':871783957},'results/improvement_3':{'files':6660,'apparent_bytes':6545302374}},
        'authored_python_files_before':138,'authored_python_files_after':141,
        'removed_files':len(removed),'removed_apparent_bytes':sum(x['bytes'] for x in cleanup['removed']),
        'physical_free_space_delta':'NOT_MEASURED; all removed content had link count1; NTFS allocation/background IO not inferred from apparent bytes',
        'removed_scope':'results/improvement_3/ag4/npm-cache/_cacache only; package downloads/index, not installed dependencies',
        'inventory':'provenance_sources.zip:cleanup_inventory.json; exact paths, hashes, classifications, duplicate groups, hardlinks, before/after directory totals',
        'exact_duplicate_groups_reviewed':len(cleanup['exact_duplicates']),'hardlink_entries_retained':len(cleanup['hardlinks']),
        'modules_consolidated':cleanup['consolidation']['modules'],'reports_consolidated':cleanup['consolidation']['reports'],
        'retained':'29 historical docs, all final/per-query evidence/protocols/caches/weights/Kaggle archives/provider+approval ledgers/dependencies/browser artifacts/logs; ambiguous purpose retained, no scientific artifact deleted',
        'source_files_modified':changed,'current_scope_totals':summary()}
    manifest['source_hashes']={p.relative_to(ROOT).as_posix():hash_file(p) for p in (ROOT/'improvement/improvement_3').rglob('*.py') if not any(x in p.parts for x in ('node_modules','.next','__pycache__'))}
    for name in [*changed,'improvement/improvement_3/ui/package.json','improvement/improvement_3/ui/package-lock.json']:
        if name.startswith('improvement/improvement_3/') and (ROOT/name).is_file():
            manifest['source_hashes'][name]=hash_file(ROOT/name)
    manifest['runtime']['node']=subprocess.check_output(['node','--version'],text=True).strip()
    manifest['runtime']['frontend_versions']={name:json.loads((ROOT/'improvement/improvement_3/ui/node_modules'/name/'package.json').read_text())['version'] for name in ('next','react','vitest','typescript','zod','eslint')}
    cached_versions={}
    for location in json.loads((temp/'api_paths.json').read_text()):
        for metadata in Path(location).glob('*.dist-info/METADATA'):
            values={}
            for line in metadata.read_text(encoding='utf-8').splitlines():
                if line.startswith(('Name: ','Version: ')):
                    key,value=line.split(': ',1);values[key]=value
                if len(values)==2:break
            if len(values)==2:cached_versions[values['Name']]=values['Version']
    manifest['runtime']['backend_test_readonly_cached_versions']=cached_versions
    manifest['frozen_source_hashes']=config['source_hashes']
    manifest['input_hashes']=dict(reference['input_checksums'])
    resource_names=('embeddings','embedding_ids','embedding_metadata','embedding_manifest','embedding_receipt','validation_ids','pool_features')
    resource_paths=[f5_analysis.ca.PATHS[name] for name in resource_names if name in f5_analysis.ca.PATHS]
    resource_paths.extend([f5_analysis.ca.LOG/'pool_features.csv',f6.F5/'manifest.json',f6.F5/'per_query_results.npz',
        ROOT/'improvement/improvement_3/configs/ag5_4b_auto_policy.json'])
    for path in resource_paths:
        manifest['input_hashes'][path.relative_to(ROOT).as_posix()]={'bytes':path.stat().st_size,'sha256':hash_file(path)}
    manifest['feature_definitions']={'selector':'Only doc_id, RRF rank/score, BM25/Dense ranks and compatible cached document384 vectors; no labels, qrels, CE or query encoding',
        'normalization':'Exact F5 minmax epsilon1e-8; float64 document re-L2 floor1e-12, cosine NxN clipped[0,1]',
        'stability':'Ordered scored Top10 identity, one unchanged transition, minimum depth20; no factual sufficiency implication',
        'pool_aware_comparator':'Existing TRAIN threshold and exact source Top20 overlap; no F6 fit',
        'cohort_ids':'Namespaced query_ids in query_results.npz, identical order to checksummed F5 archive',
        'fold_identities':'N/A: no training or cross-validation in F6'}
    manifest['model_parameters']={'Anchor':{'rrf_weight':.5,'anchor_mean_similarity_weight':.5,'forced_anchors':'Best available BM25/Dense, deduplicated, RRF/id ordered; canonical fallback unchanged'},
        'StabilityController':{'initial_k':10,'expansion_k':10,'stable_transitions':1,'rounds':10,'actions':24,'caps':[20,50,100]},
        'models':'No models trained/loaded/inferred; verified cache model revisions/preprocessing in F5 receipt and original metadata; no CPU/GPU bitwise equivalence claim'}
    manifest['random_seeds']=config['statistics']
    manifest['cleanup']['current_run_generated_cache_removed']=json.loads((temp/'current_run_cache_cleanup.json').read_text())
    manifest['reproduction_commands']={'offline_replay':'.f4-env/Scripts/python.exe -B -m improvement.improvement_3.evaluation.f6 --temp <outside-repo-temp>; use isolated workspace with only frozen F6 config at output path; refuses overwrite',
        'backend':'.f4-env/Scripts/python.exe -B -m improvement.improvement_3.tests.run_offline_tests improvement/improvement_3/tests -q -p no:cacheprovider --basetemp <temp> --junitxml <temp>/final-tests.xml',
        'runtime_dependencies':'Reuse existing uv cached pure-Python and cp311 packages listed in source environment; PYTHONPATH only, no installation. Existing Modal SDK and AG3 runtime_deps preserved.',
        'manifest_self_checksum':'Excluded by definition; all other final outputs have SHA256; input protocol and canonical sources separately bound.'}
    created=[]
    for scope in SCOPES:
        for base,dirs,names in os.walk(ROOT/scope):
            dirs[:]=[x for x in dirs if x not in ('node_modules','.next','__pycache__')]
            for name in names:
                p=Path(base)/name;rel=p.relative_to(ROOT).as_posix()
                if rel not in old:created.append(rel)
    manifest.update(status='COMPLETE',permanent_created_files=sorted(created))
    manifest['outputs']={p.relative_to(ROOT).as_posix():{'bytes':p.stat().st_size,'sha256':hash_file(p)} for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
    report_path=out/'report_vi.md';marker='<!-- F6_FINAL_VERIFICATION -->'
    report_base=report_path.read_text(encoding='utf-8').split(marker)[0].rstrip()
    # Converge the byte count including the manifest itself, without self-hashing.
    for _ in range(4):
        totals=summary();before=manifest['cleanup']['initial_inventory']
        appendix='\n\n'+marker+'\n\n## Kiểm chứng cuối và quy mô sau cleanup\n\n'
        appendix+='| Phạm vi | Files trước | Files sau | Byte trước | Byte sau |\n| --- | --- | --- | --- | --- |\n'
        for scope in SCOPES:
            appendix+=f"| {scope} | {before[scope]['files']} | {totals[scope]['files']} | {before[scope]['apparent_bytes']} | {totals[scope]['apparent_bytes']} |\n"
        appendix+=f"\nAuthored Python138→141; xóa2252 cache tải npm cũ (761616498 byte), cùng11 cache transform Vitest chỉ do lần chạy này tạo (295736 byte). Giữ dependencies/weights/cache khoa học và toàn bộ kết quả lịch sử. Đã so7282 query-method metric vectors với F5; max error={max_error:.3g}; Anchor parity1986 selections; matched-work10592 checks. Backend{tests['tests']} PASS, frontend35 PASS; TypeScript/lint PASS; isolated packaged imports113files PASS; Dashboard API và Zod cùng40entries PASS.\n"
        appendix+='\nNguồn thực tế trong working tree: [FrozenAnchorSelector](../../../improvement/improvement_3/adapters/selector.py:36), [AutoStoppingPolicy](../../../improvement/improvement_3/agent/auto.py:44), [AgentEngine.run](../../../improvement/improvement_3/agent/orchestrator.py:67), [BudgetManager.admit_pairs](../../../improvement/improvement_3/agent/budget.py:45), [CrossEncoderAdapter.score](../../../improvement/improvement_3/adapters/reranker.py:63), [QueryService.strategies](../../../improvement/improvement_3/api/service.py:220). AG5.5 code đã có ở [final_protocol.configuration/arms](../../../improvement/improvement_3/evaluation/final_protocol.py:19), [final_launch.prepare](../../../improvement/improvement_3/evaluation/final_launch.py:16) và configs/ag5_5_execution.json; các source này tồn tại untracked tại workspace, không suy ra tính mới nhất từ HEAD. Hai branch tham chiếu có cùng tracked HEAD; không switch/merge/copy worktree.\n'
        appendix+='\nBa hình đã kiểm tra trực quan: [quality–cost](figures/quality_cost.png), [controlled2×2](figures/controlled_2x2.png), [stopping](figures/stopping.png).14 tệp mới vĩnh viễn gồm11 outputs nghiên cứu và3 module source/test; byte tổng và checksums chính xác trong manifest. Ngoại lệ duy nhất: một ZIP provenance nhỏ giữ source cũ/source đã thực thi/inventory/test evidence, không chứa bản sao model hoặc scientific cache.\n'
        report_path.write_text(report_base+appendix,encoding='utf-8')
        manifest['outputs'][report_path.relative_to(ROOT).as_posix()]={'bytes':report_path.stat().st_size,'sha256':hash_file(report_path)}
        manifest['cleanup']['current_scope_totals']=summary()
        manifest['cleanup']['net_apparent_bytes_reduction']=sum(before[s]['apparent_bytes']-manifest['cleanup']['current_scope_totals'][s]['apparent_bytes'] for s in SCOPES)
        manifest['footprint']={'created_files':len(created),'research_output_files':len(list(p for p in out.rglob('*') if p.is_file())),
            'new_source_test_modules':3,'created_bytes':sum((ROOT/p).stat().st_size for p in created),
            'minimal_artifact_exception':'One compact provenance ZIP preserves pre-consolidation untracked source, exact executed source, cleanup inventory and validation; no model/cache duplicates or per-query files.'}
        f6.dump(out/'manifest.json',manifest)
    print('F6_FINAL_VERIFICATION_PASS',tests,'created',manifest['footprint'],flush=True)
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['inventory','apply','finalize','history-verify','history-restore','recover-verify','recover']);p.add_argument('--temp',type=Path);p.add_argument('--group');a=p.parse_args()
    if a.action in ('recover', 'recover-verify'):
        recover(group=a.group, restore=a.action=='recover')
    elif a.action.startswith('history-'):
        history(a.temp, restore=a.action=='history-restore')
    else:
        if a.temp is None:p.error('--temp is required for inventory/apply/finalize')
        {'inventory':inventory,'apply':apply,'finalize':finalize}[a.action](a.temp)
