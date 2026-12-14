"""Focused documentation-integrity checks and closure manifest; no experimental imports."""
from __future__ import annotations
from closure_support import *
from closure_package import CLAIMS,save_json
import hashlib,re,ast,subprocess


def sha(path: Path) -> str:
    """Hash an eligible non-validation artifact."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """Check preserved bytes, report structure, references and machine-readable decisions."""
    snapshot=json.loads((D/'preservation_snapshot.json').read_text(encoding='utf-8'))
    failures=[];preserved=0;metadata=0;exceptions=[]
    for item in snapshot:
        p=Path(item['path'])
        if item['metadata_only']:
            metadata+=1
            if not p.exists() or p.stat().st_size!=item['bytes']:failures.append('Metadata changed: '+str(p))
            continue
        current=sha(p)
        if p==BASE/'README.md':
            archive=F/'historical_readme_pre_2c5.md'
            if sha(archive)!=item['sha256']:failures.append('Historical README archive mismatch')
            exceptions.append(dict(path=str(p.relative_to(ROOT)),reason='Explicitly authorized final navigation update',original_sha256=item['sha256'],current_sha256=current,archive=str(archive.relative_to(ROOT)),archive_sha256=sha(archive),old_manifests_modified=False))
        elif current!=item['sha256']:failures.append('Preserved artifact changed: '+str(p))
        else:preserved+=1
    documents={};links=0
    for p in F.glob('*.md'):
        if p.name=='historical_readme_pre_2c5.md':continue
        text=p.read_text(encoding='utf-8-sig')
        if '\ufffd' in text:failures.append('Unicode replacement character: '+p.name)
        for u in re.findall(r'(?<!!)\[[^\]]*\]\(([^)]+)\)',text):
            if u.startswith(('http','#')):continue
            target=u.split('#')[0].strip('<>')
            if target:
                links+=1
                if not (p.parent/target).exists():failures.append('Broken link: '+p.name+' -> '+target)
        documents[p.name]={'bytes':p.stat().st_size,'words':len(text.split()),'sha256':sha(p)}
    for lang,chapterword in [('en','Chapter'),('vi','Chương')]:
        p=F/f'improvement_2c_final_report_{lang}.md';text=p.read_text(encoding='utf-8')
        numbers=[int(n) for n in re.findall(r'^## '+chapterword+r' (\d+)',text,re.M)]
        if numbers!=list(range(1,21)):failures.append('Twenty chapters missing: '+lang)
        if any(f'E{i:02}' not in text for i in range(1,15)):failures.append('Equation inventory missing: '+lang)
        if len(text.split())<10000:failures.append('Full report unexpectedly short: '+lang)
    if len(CLAIMS)!=43 or len({r['claim_id'] for r in CLAIMS})!=43:failures.append('Claims uniqueness/count')
    for c in CLAIMS:
        for path in c['artifact_path'].split('; '):
            if not (ROOT/path).exists():failures.append('Missing claim artifact: '+c['claim_id']+' '+path)
    # Parse only the new documentation builders; do not import project experiment code.
    new_scripts=[p for p in (BASE/'scripts').glob('*.py') if p.name.startswith(('closure_','consolidate_research'))]
    for p in new_scripts:ast.parse(p.read_text(encoding='utf-8-sig'))
    decision=json.loads((D/'final_decision.json').read_text(encoding='utf-8'))
    if decision['advancement_decision']!='NOT_ACCEPTED' or decision['research_closure']!='CLOSED_WITH_INCONCLUSIVE_FINDINGS':failures.append('Decision inconsistency')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='mth/improvement_2C':failures.append('Wrong branch')
    gitignored=[]
    for p in [BASE/'README.md',*F.glob('*')]:
        if not p.is_file():continue
        cp=subprocess.run(['git','check-ignore','--no-index',str(p.relative_to(ROOT))],cwd=ROOT,text=True,capture_output=True)
        if cp.returncode==0:gitignored.append(str(p.relative_to(ROOT)))
        elif cp.returncode!=1:failures.append('check-ignore error: '+cp.stderr)
    if gitignored:failures.append('Durable source package unexpectedly ignored: '+str(gitignored))
    # Inventory of NEW closure outputs; avoid cyclic fingerprints of inventories/manifests.
    omit={'manifest.json','closure_output_inventory.csv','integrity_verification.json','research_summary.json'}
    outputs=[p for folder in (F,D) for p in folder.rglob('*') if p.is_file() and p.name not in omit]+new_scripts+[BASE/'README.md']
    rows=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p),role='New closure evidence/documentation or authorized navigation') for p in sorted(set(outputs))]
    with (D/'closure_output_inventory.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','bytes','sha256','role']);w.writeheader();w.writerows(rows)
    audit=dict(B['integrity']);audit.update(status='PASSED_WITH_DOCUMENTED_PROVENANCE_AND_README_LIMITATIONS' if not failures else 'FAILED',authorized_README_change_pending=False,historical_files_unchanged=preserved,validation_files_metadata_only=metadata,authorized_historical_changes=exceptions,closure_checks={'failures':failures,'markdown_links_checked':links,'claims_checked':len(CLAIMS),'source_builders_AST_checked':len(new_scripts),'reports':documents,'source_retention_candidates_ignored':gitignored,'branch':branch,'new_training_or_statistics':False,'historical_tests_rerun':False},historical_freeze_guard_note='Old manifest hashes remain unchanged; current navigation README intentionally differs. Isolated original snapshot required for any future authorized replay.')
    save_json(D/'integrity_verification.json',audit)
    summary={'scope':'Preserved TRAIN647 OOF results; no new experiment','results':B['consolidated'],'primary_comparisons':B['primary'],'decision':decision,'recorded_historical_tests':B['tests_recorded'],'limitations':['OBSERVED_ONLY cache provenance','No independent held-out or cross-domain learned-selector evidence','Weighted follow-up exploratory','Validation contents not inspected','Ignored raw artifacts/external dependencies not bundled','README historical guard exception disclosed']}
    save_json(D/'research_summary.json',summary)
    # Add final audit/summary/inventory after writing them; only manifest itself is unhashed.
    manifestfiles=rows+[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p),role='Closure audit/index/summary') for p in [D/'integrity_verification.json',D/'research_summary.json',D/'closure_output_inventory.csv']]
    save_json(D/'manifest.json',{'stage':'2C.5','kind':'Documentation-only reproducibility manifest','branch':branch,'inputs':'preservation_snapshot.json and evidence_bundle.json; original phase manifests unmodified','outputs':manifestfiles,'self_hash_excluded':True,'historical_exceptions':exceptions,'restrictions':{'new_experiments':False,'VALIDATION_contents_accessed':False,'TEST_accessed':False,'Improvement3_accessed':False,'dependency_installation':False,'commit_push_merge':False},'result':audit['status']})
    print(json.dumps({'status':audit['status'],'preserved_nonexception_files':preserved,'validation_metadata_only':metadata,'authorized_README_exceptions':len(exceptions),'links':links,'claims':len(CLAIMS),'failures':failures},ensure_ascii=False))
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
