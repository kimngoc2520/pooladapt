"""Preparation reports, exact reproduction instructions and preservation evidence."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
from .audit import ROOT,BASE,OUT
from .common import read,sha,atomic,require,csv_rows,csv_write


def preservation() -> dict:
    """Compare pre-existing research bytes, index, refs and checkout identity."""
    before=read(OUT/'workspace_before.json')
    def git(*args: str) -> str: return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    mismatches=[]
    for group in ('preserved_source_hashes','router_files'):
        for name,expected in before[group].items():
            p=ROOT/name
            if not p.is_file() or sha(p)!=expected: mismatches.append(name)
    checks=dict(branch=git('branch','--show-current')==before['branch'],head=git('rev-parse','HEAD')==before['head'],
        index=sha(ROOT/'.git/index')==before['index_sha256'],refs=git('for-each-ref','--format=%(refname:short) %(objectname)','refs/heads')==before['refs'],
        historical_bytes=not mismatches,tracked_modifications=git('diff','--name-only').splitlines()==before['modified'])
    untracked=set(git('ls-files','--others','--exclude-standard').splitlines()); old=set(before['untracked'])
    added=sorted(untracked-old); outside=[n for n in added if not n.startswith('improvement/pooladapt_router/fiqa/')]
    checks.update(preexisting_untracked_retained=old<=untracked,new_source_scope=not outside)
    result=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,mismatches=mismatches,outside_additions=outside,
        branch=before['branch'],head=before['head'],preserved_files=sum(len(before[g]) for g in ('preserved_source_hashes','router_files')),
        preexisting_tracked_modifications=len(before['modified']),preexisting_untracked_files=len(old),new_untracked_source_files=len(added),
        original_index_sha256=before['index_sha256'],new_source_files=added,commit_push_cloud_operations=0)
    atomic(OUT/'preservation_check.json',result); require(result['status']=='PASS','Historical preservation failure '+json.dumps(checks)); return result


def run() -> None:
    """Write English research evidence and Vietnamese concrete execution guide."""
    upload=OUT/'final_upload_v1'; config=read(upload/'execution_config.json'); pack=read(OUT/'package_report.json')
    validation=read(OUT/'packaging_validation.json'); tests=read(OUT/'test_results.json'); saved=preservation()
    input_bytes=sum(p.stat().st_size for p in upload.iterdir()); filenames='\n'.join('- `'+p.name+'`' for p in sorted(upload.iterdir()))
    prefix='.task-report-env/Scripts/python.exe -B improvement/pooladapt_router/fiqa/local.py'
    feature_rows=[]
    for i,name in enumerate(config['feature_schemas']['FULL']):
        source=('FiQA query tokens and full-corpus BM25 IDF' if i<4 else 'BM25/Dense full Top100 lists and retained RRF100 ranks/scores' if i<12 else 'Top20 corpus token sets' if i==12 else 'Frozen pre-CE selected IDs and hydrated corpus cosine')
        feature_rows.append(dict(position=i,name=name,status='COMPATIBLE_WITH_FIQA_ADAPTER',availability='PRE_CE',source=source,ce_input=False,qrel_input=False,normalization_fitted=False,missing_policy='Undefined rank correlation / no in-vocabulary IDF -> JSON null and matrix NaN; report counts, defer imputation to future training'))
    atomic(OUT/'feature_compatibility_report.json',dict(features=feature_rows,ordered_schema=config['feature_schemas'],incompatible=[],
        differences=['FiQA corpus BM25 IDF replaces SciFact corpus statistics, with identical tokenizer/BM25 formulas','Similarity uses the verified historical FiQA document vectors; historical CPU/GPU mixed provenance is retained','Three selector Jaccards and dual-retriever fraction preserve the R2 contract','No fitted normalization, feature selection, CE or qrel inputs'],source_manifest='frozen_source_manifest.json'))
    matrix=list(csv_rows(OUT/'resource_reuse_matrix.csv'))
    for row in matrix:
        if row['reuse_decision']=='MISSING':
            row['split']='TRAIN'; row['provenance_status']='No compatible TRAIN cache found in inspected inventory; not inferred from TEST coverage'
            row['estimated_compute_time']='GPU CE:550000 pairs /25-150 pairs/s =1.0-6.1h; query embedding and CPU retrieval/analysis additional; unmeasured forecast' if 'ce_score' in row['resource_name'] else 'Kaggle CPU/GPU stage forecast included in1.5-7h total; not measured locally'
    csv_write(OUT/'resource_reuse_matrix.csv',matrix)
    (OUT/'resource_recovery_audit.md').write_text('''# FiQA F1 resource recovery audit

Verified corpus:57,638 unique documents, exact requested corpus and document-order SHA256. Verified embeddings:57,638x384 float32, finite, L2 norms within1.20e-7, IDs in exact corpus order. The handover ZIP and model ZIP match both requested historical SHA256 values; original cache ZIP absence does not block reuse. Pinned extracted Dense/CE model bytes match model_lock.json. Thirty-eight empty corpus texts are retained unchanged. Dense document preprocessing is title + space + text, max256, L2 normalized; queries are text only. CE is cross-encoder/ms-marco-MiniLM-L-6-v2 revision233902d25c440f23af6f7d6e94d2946bac0bee0a, max512, query/text pairs (corpus title excluded), raw Identity logits, FP32.

Recovery inspected data/fiqa TRAIN declarations; results/cross_domain cache_complete/cache, fiqa_cache, fiqa_preparation_final, fiqa_task_a_release, Task A handover, fiqa_transfer/model_lock and model ZIP; Improvement2 cross-domain source; Improvement3 resources/cloud/Kaggle/evaluation shared source; AG5.3a, AG5.3b and AG5.5/5bc safe resource manifests; Router R1/R2 source and feature contract. Available Git branch/object source metadata was inspected without checkout changes. Historical private TEST archives and per-query benchmark outcomes were not opened. A broad AG5.5 resource BIN was inspected by safe member names/resource declarations, not executed or transferred wholesale. Its TEST-specific wrappers/approvals were excluded.

Direct reuse: verified corpus, complete document embeddings, document IDs, model files, pure-Python rank_bm25 0.2.2. Reuse with adapters: exact R1 action/selection/metrics/reward/soft-target/bootstrap spans, exact R2 ordered schema, original BM25 tokenizer/index/retrieval and RRF, historical offline GPU and archive/checkpoint design. The generated frozen_core.py records every exact AST span and full original source hash; it omits dataset-loading globals, API dependencies and SciFact cohort assumptions. GPU/checkpoint wrappers are isolated FiQA adaptations, not claims of byte-identical reuse.

No compatible TRAIN query embeddings, BM25/Dense Top100 retrieval, RRF pools, candidate/query feature cache, CE full-pool scores, outcomes or persisted BM25 index were found in the inspected inventory. TEST648 coverage cannot establish TRAIN5500 compatibility. Candidate-level features are derived from saved ranks/scores/membership, without an extra neural model. No compatible partial TRAIN cache was silently merged. Future continuation reuses only stages matching the exact full campaign identity and checksums.

Required new GPU work:5,500 query embeddings and at most550,000 CE pairs. Document re-encoding is unnecessary and prohibited. Kaggle CPU work:one BM25 initialization per process, sparse retrieval, frozen feature/selector construction, cache-only action replay, TRAIN evaluation/Oracle/bootstrap, exports. Dense query retrieval uses bounded GPU matrix products against the hydrated corpus cache. Local work:authorized TRAIN extraction, streaming checks, packaging, synthetic fixtures and later import; no full local BM25 or real model inference.

TRAIN audit:5,500 IDs,14,166 qrel rows, all5,500 with positive relevance; no duplicates, exclusions, missing text, invalid qrels or missing corpus references. Multi-split queries are filtered by ID token before decoding TRAIN text. Source identities are frozen now; original BEIR download/dataset revision linkage remains incomplete. The existing embedding cache mixes historical CPU/GPU generation, which this phase records without upgrading provenance or asserting runtime parity. Existing TEST-local-only governance remains intact; this new explicitly requested TRAIN qrels payload has a separate pending private transfer approval.
''',encoding='utf-8')
    guide=f'''# Hướng dẫn chạy FiQA F1 — chờ phê duyệt bên ngoài

Chuẩn bị local đã hoàn tất; chưa upload và chưa chạy Kaggle. Cohort: **5.500 TRAIN query,14.166 qrel,0 loại trừ**. Một Run All xử lý toàn cohort qua110 batch nội bộ50 query. Không có điểm dừng xin duyệt từng batch. Không huấn luyện Router.

## 1. Phê duyệt một lần

Phạm vi cần chủ sở hữu duyệt: chuyển private corpus/cache/model đã xác minh và đúng5.500 TRAIN query cùng14.166 qrel TRAIN; chạy toàn550.000 cặp CE tối đa trên GPU T4 miễn phí, CPU hậu xử lý miễn phí; mọi batch và phiên tiếp tục cùng contract; tải checkpoint/output và kiểm tra/import local. Không trả phí. Không gồm DEV/TEST, Modal, LLM API hoặc huấn luyện. Receipt hiện `approved:false`, không có thời hạn ngắn tùy ý.

Chỉ **sau khi chủ sở hữu đồng ý phạm vi trên**, ghi receipt bằng lệnh này tại `D:\\NAM 4\\pooladapt` (thay tên):

```powershell
{prefix} approve --owner "TEN_CHU_SO_HUU" --approve-private-train-full-cohort-free-only
```

Lệnh chỉ ghi nhận xác nhận, không upload/chạy cloud. Nó kiểm tra lại hash notebook, manifest, config và cả3 BIN. Không chạy lại packager sau khi duyệt hoặc giữa campaign. Receipt được bind với toàn cohort/config/nguồn/notebook/resources; tiếp tục cùng contract không cần receipt riêng từng batch.

## 2. Upload chính xác

Thư mục duy nhất: **`D:\\NAM 4\\pooladapt\\results\\pooladapt_router\\fiqa\\f1\\final_upload_v1`**.

Tạo Kaggle Dataset **Private**, tên gợi ý `pooladapt-fiqa-router-f1-private-v1`. Upload đúng9 file sau, giữ nguyên tên và đuôi `.bin`:

{filenames}

Tổng hiện tại **{input_bytes:,} byte ({input_bytes/1024**2:.2f} MiB)**; receipt sau xác nhận chỉ tăng rất ít byte. `fiqa_router_train_qrels.bin` là qrels **TRAIN** riêng cho evaluator. Các BIN là ZIP hợp lệ nhưng dùng đuôi BIN để tránh tự giải nén. Không upload cả thư mục results, notebook vào Dataset, validation_extracted, prepared_train, workspace snapshot, các archive TEST cũ, R1/R2, venv, token hoặc API key. Không cần các ZIP handover/model cũ hoặc bản corpus/cache thứ hai.

## 3. Notebook và Run All

Kaggle → New Notebook → File/Import Notebook, chọn **`D:\\NAM 4\\pooladapt\\results\\pooladapt_router\\fiqa\\f1\\fiqa_router_full_cohort.ipynb`**. Add Input private Dataset vừa tạo. Notebook tự tìm tên file, không phụ thuộc owner/slug; tên trùng ở nhiều input sẽ bị từ chối.

Chọn **Tesla T4** (nếu T4x2 thì code chỉ dùng GPU0), **Internet OFF**, notebook/output private. Kiểm tra tài khoản còn quota GPU miễn phí; không bật phương thức tính phí. Chọn image tương thích profile Python3.13 đã thành công trước đây: numpy2.1.3,torch2.11.0+cu130,sentence-transformers5.7.0,transformers5.20.2,tokenizers0.23.3; rank_bm25 0.2.2 đã có trong BIN. Nếu môi trường khác, notebook dừng với tên package/phiên bản sai; chọn lại image phù hợp, không tự pip install hoặc tải model mới. Profile native này chưa được chạy lại cho F1.

Chạy **Run All**, hoặc Save Version → **Save & Run All** để lưu output của phiên hoàn tất. Chạy cả2 code cell theo thứ tự; không sửa config/cắt cohort. Dòng log `[01/10]` đến `[10/10]` kèm số query, CE, batch, elapsed/ETA, RAM/GPU và checkpoint. Dự báo **1,5–7 giờ**:550.000 CE /25–150 cặp/giây cộng query encoding, BM25/retrieval, feature, bootstrap và I/O. Đây là kịch bản ước lượng, chưa đo trên F1; ETA cập nhật từ tiến độ thật, không ngoại suy trực tiếp AG5.5. Dự phòng RAM host **2–5 GiB**, VRAM **1–3 GiB**, đĩa làm việc **2–4 GiB**; kiểm tra tối thiểu3GiB trống trước khởi tạo. Các số peak sẽ được ghi khi chạy.

Kaggle công bố tối đa12giờ cho một phiên CPU/GPU; quota GPU miễn phí phụ thuộc tài khoản/tình trạng dịch vụ. Xem [Notebook docs](https://www.kaggle.com/docs/notebooks) và [GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage), đối chiếu UI thực tế. Code dự trù11giờ gồm15phút export; thời gian cấp thực tế ngắn hơn cần dừng an toàn sớm bằng interrupt một lần (không force kill).

## 4. Checkpoint và phiên tiếp tục

Mỗi query lưu riêng vector, retrieval/pool, feature/selection, CE và outcomes; CE commit từng subbatch8 cặp, không chờ hết50 query. Mỗi batch hoàn tất có checksum riêng. Mỗi5 batch (250 query), hoặc khi dừng an toàn, export đè nguyên tử rolling bundle tại `/kaggle/working/fiqa_router_checkpoint.bin`, kèm `fiqa_router_checkpoint.sha256.json` và `.manifest.json`.

1. Trong Output/file browser, tải **cùng một phiên bản** `fiqa_router_checkpoint.bin` và `fiqa_router_checkpoint.sha256.json` sau khi log báo export hoàn tất. SHA không khớp thì tải lại cả cặp. Chỉ giữ một rolling bundle trên server; có thể lưu nhiều bản download trên máy.
2. Khi gần giới hạn phiên, interrupt **một lần**, chờ query hiện tại kết thúc và log export. Đừng bấm force-stop nhiều lần.
3. Phiên Kaggle mới: attach lại cùng private input9 file; tạo/attach thêm private Dataset chứa đúng một cặp checkpoint vừa tải, giữ nguyên tên. Import/chạy lại **cùng notebook**, Internet OFF và T4GPU0. Không rebuild package, không đổi cohort/model/config.
4. Runner xác minh identity và hash, bỏ qua query vector/stage/CE subbatch đã commit, chỉ tính phần còn thiếu. Không cần xin duyệt từng batch hay từng phiên tiếp tục cùng contract. Nếu còn thư mục working đồng thời có checkpoint attach, runner từ chối ghi đè; dùng phiên sạch hoặc chỉ working checkpoint hiện có.

`/kaggle/working` **không được bảo đảm tồn tại** sau mất/đóng phiên. Checkpoint chỉ khôi phục qua file đã tải hoặc output của Save Version đã lưu; notebook không tự upload lên dịch vụ ngoài. Tải rolling checkpoint định kỳ, đừng đợi hết quota. Dừng cưỡng bức giữa GPU và commit có thể để marker `inflight`: code dừng rõ ràng thay vì đoán và tự chạy lặp cặp chưa xác định. Giữ nguyên bundle để kiểm tra; dùng bản checkpoint sạch gần nhất nếu cần, chấp nhận mất phần chưa được xuất. Không hứa exactly-once đối với công việc chưa commit hoặc chưa download.

## 5. Output và import local

Khi đủ5.500 query và phân tích TRAIN xong, tải3 file:

- `fiqa_router_full_output.bin`
- `fiqa_router_full_output.sha256.json`
- `fiqa_router_full_output.manifest.json`

Download dự kiến **80–250 MiB** nén; đây là ước lượng, kích thước thật nằm trong sidecar sau chạy. Output có27.500 stage file tối đa cùng matrix/diagnostics/bootstrap, không có bản sao model/corpus embedding hoặc qrels. CE cache có query/doc ID, pool identity và score theo thứ tự; identity/reproduction bind model/config/nguồn. `PARTIAL` không được công nhận là COMPLETE.

Giả sử tải vào `D:\\NAM 4\\pooladapt\\downloads`, chạy tại repo:

```powershell
{prefix} import "downloads/fiqa_router_full_output.bin" --sidecar "downloads/fiqa_router_full_output.sha256.json" --destination "results/pooladapt_router/fiqa/f1/imports/run_v1"
{prefix} import --summary "results/pooladapt_router/fiqa/f1/imports/run_v1"
```

Importer tạo thư mục phiên bản **mới**, kiểm hash toàn archive/từng member, query/candidate/action alignment,550.000 score,55.000 action outcomes +5.500 Full100, completion và contract; dùng stream/mmap, không suy luận hoặc đánh giá lại. Giữ nguyên file tải. Dùng tên `run_v2` nếu thư mục đã có. Chỉ khi muốn kiểm checkpoint PARTIAL riêng mới thêm `--allow-partial`; cờ này không đổi PARTIAL thành COMPLETE.

## 6. Kiểm tra local và tái lập

```powershell
{prefix} test
{prefix} validate-package
```

Kết quả hiện tại: **{tests['passed']} passed**, không có model thật, không full local BM25. Packaging `{validation['status']}` gồm3archive, hash/member, cache mmap, notebook syntax, extracted import closure và dependency offline. Native Kaggle/T4 chưa được kiểm chứng; không coi fixture là số đo tốc độ hay chất lượng FiQA. Khi cần tái tạo một campaign mới từ nguồn local đã xác minh: `{prefix} package`, rồi validate và xin phê duyệt cho identity mới.
'''
    (OUT/'FINAL_UPLOAD_README.md').write_text(guide,encoding='utf-8')
    english=f'''# F1 preparation report

Status: LOCAL_PREPARATION_VERIFIED; external transfer approval PENDING; native Kaggle execution NOT EXECUTED. Prepared {config['queries']} FiQA TRAIN queries,14,166 positive qrels, zero exclusions. No DEV/TEST outcomes were used. No corpus or query encoder/model inference ran locally; synthetic fixtures use generated matrices and scores only. No full local BM25, Router training, Modal, API call, upload, commit or push.

Reuse and provenance evidence: resource_recovery_audit.md, resource_reuse_matrix.csv, source_provenance.json, train_cohort_manifest.json, frozen_source_manifest.json. Corpus and complete57638x384float32 cache, pinned Dense/CE snapshots and offline rank_bm25 are verified. TRAIN-specific query embeddings/retrieval/CE/features/outcomes were not found. Required new GPU work:5500 query vectors and at most550000 successful new CE pairs in a clean campaign. R1 actions reuse each full-pool score; expected55000 action rows and5500 separate Full100 references. CE inputs use corpus text without title; dense corpus cache remains title-space-text. No claim of numerical/runtime parity with historical SciFact or CPU/GPU cache generation.

Protocol: frozen_experiment_protocol.json before any real outcome analysis;16 original ordered R2 features with FiQA corpus statistics, exact R1 policies and metric/reward/soft-target/bootstrap spans. Lambda grid0,.01,.025,.05,.1; caps10,20,50; temperature.1;10000 paired TRAIN-query bootstrap resamples with250-row count chunks. Oracle estimates are TRAIN upper bounds, not learned-model evaluation; unmatched-cost quality comparisons are explicitly labeled. Missing features remain null/NaN and are counted; no global preprocessing is fitted. Deterministic nested ID-only learning-curve subsets647/1500/3000/5500 for seeds5401/5402/5403 are saved without training.

Runtime forecast (not measured):550000CE /25–150pairs/s =1.0–6.1h plus query encoding, BM25/retrieval, selectors/features, bootstrap and I/O; total planning range1.5–7h. Do not extrapolate AG5.5 repeated benchmark trials. Host RAM2–5GiB, GPU1–3GiB, working disk2–4GiB; preflight requires3GiB free and workload-based BM25/RAM reserve. Input upload {input_bytes:,}bytes ({input_bytes/1024**2:.2f}MiB), predicted output80–250MiB compressed. Record actual resource and throughput measurements on Kaggle; these forecasts are not admission guarantees.

Reliability: per-stage atomic files, separate query-vector checkpoint, durable CE subbatch8 commits, immutable cohort/config/model/source binding, independent completed-batch hashes; rolling bundle every250queries and on controlled interruption. Entire5500 scope runs automatically, with a session-time cutoff and export reserve. Resume reads committed stages, never reexecutes completed CE subbatches. Ambiguous inflight work after hard termination fails closed; no claim of exactly-once GPU work across process death or recovery from an older downloaded checkpoint. Uploaded and working checkpoint conflicts fail without overwriting. Saved/downloaded bundles are required because Kaggle working storage is ephemeral. Exported files include reusable stage caches, quality/cost/reward/soft matrices, query ordering, selectors, metrics, Oracle/bootstrap diagnostics, feature schema/missingness, runtime/accounting/environment, receipt and reproduction configuration. Model weights/corpus vectors/qrels are excluded from output.

Local import: stream archive/member hashing and per-query checks, mmap numeric matrices, new version directory, no inference or quality metric reevaluation. Complete imports require all5500 vectors/pools/feature rows/CE records/outcomes,550000 scores,55000 action outcomes and5500 reference outcomes plus matching identities. The receipt remains bound to the exact cohort, sources, resource BINs, config, manifest and notebook; one explicit owner scope covers free private execution and same-contract continuation, not paid use.

Validation: {tests['passed']} synthetic tests passed; real packaging validation {validation['status']}. See test_results.json and packaging_validation.json. The exact saved Kaggle environment and actual T4 inference remain unverified for this new F1 runner, including native model API/truncation/score execution, memory peaks and throughput. Environment mismatch fails with package/version diagnostics and no automatic network installation. These limitations cannot be resolved by local mocked tests without violating the requested compute boundary.

Preservation: {saved['preserved_files']} pre-existing files compared byte-for-byte, all checks PASS; branch {saved['branch']}; HEAD {saved['head']}. Git index, branch refs, prior tracked modifications and prior untracked work are preserved. All new implementation files are isolated under improvement/pooladapt_router/fiqa; all prepared artifacts under results/pooladapt_router/fiqa/f1 (ignored research output). No R1/R2 conclusions or Studio/production code were changed. See preservation_check.json and workspace_before.json.

Exact commands and owner review are in FINAL_UPLOAD_README.md. Only the owner should materialize the pending consolidated approval after reviewing the concrete package; no external execution has been initiated.
'''
    (OUT/'preparation_report_en.md').write_text(english,encoding='utf-8')
    (OUT/'consolidated_execution_scope.md').write_text('''# Consolidated approval draft — PENDING

Requested owner decision: approve private transfer of the exact verified F1 resource BIN,5500 FiQA TRAIN query records and14166 TRAIN qrels, configuration and receipt; process all110 internal batches on available FREE Kaggle T4GPU0 with CPU postprocessing, no paid fallback; download periodic checkpoints and final output, continue remaining work across sessions with the same frozen identity, and stream-verify/import locally. No separate batch approval. No arbitrary short expiry. No DEV/TEST, Modal, external LLM, training, production changes or Git publication.

Binding values are in final_upload_v1/execution_receipt.json and input_manifest.json: exact cohort, all resource/query/qrel BINs, source files, config and notebook SHA256. approved=false is intentional. FINAL_UPLOAD_README.md gives the explicit owner command for recording approval after review; generating this draft did not confer external authorization.
''',encoding='utf-8')
    receipt=read(upload/'execution_receipt.json')
    if receipt['approved']:
        from datetime import datetime,timedelta,timezone
        from .common import validate_authorization
        validate_authorization(receipt)
        start=receipt['activated_utc']; end=receipt['expires_utc']
        local_end=datetime.fromisoformat(end).astimezone(timezone(timedelta(hours=7))).isoformat()
        guide_path=OUT/'FINAL_UPLOAD_README.md'; text=guide_path.read_text(encoding='utf-8')
        text=text.replace('# Hướng dẫn chạy FiQA F1 — chờ phê duyệt bên ngoài','# Hướng dẫn chạy FiQA F1 — đã được phê duyệt')
        first=text.index('## 1.'); last=text.index('## 2.')
        section=f'''## 1. Receipt đã kích hoạt — không cần xin duyệt lại

Chủ sở hữu đã phê duyệt trong cuộc trò chuyện. `execution_receipt.json` hiện `approved:true`, `OWNER_APPROVED_FREE_ONLY`.

- Kích hoạt UTC: **{start}**.
- Hết hạn UTC (không bao gồm thời điểm này): **{end}**.
- Hết hạn giờ Việt Nam: **{local_end}**.
- Hiệu lực đúng **7 ngày (168 giờ)**, gồm mọi batch và phiên checkpoint tiếp tục cùng contract. Không chạy lại lệnh approve để kéo dài hạn.

Phạm vi: private 5.500 TRAIN query,14.166 qrel TRAIN và tài nguyên đã xác minh; toàn110 batch, tối đa550.000 cặp CE duy nhất; GPU/CPU Kaggle miễn phí; feature/replay/evaluation/Oracle TRAIN; checkpoint, continuation và import local. Không DEV/TEST, huấn luyện Router, trả phí, Modal, LLM API, commit/push. Code kiểm cửa sổ thời gian trước chạy/resume và tại ranh giới query an toàn. Nếu hết hạn, giữ checkpoint và xin gia hạn chủ sở hữu; không xóa cache để tính lại.

Chưa upload hoặc thực thi Kaggle. Dùng đúng notebook và9 file vừa cập nhật ở dưới; không rebuild package giữa campaign.

'''
        text=text[:first]+section+text[last:]; guide_path.write_text(text,encoding='utf-8')
        path=OUT/'preparation_report_en.md'; text=path.read_text(encoding='utf-8')
        text=text.replace('external transfer approval PENDING','external transfer scope OWNER_APPROVED_FREE_ONLY')
        text=text.replace('Only the owner should materialize the pending consolidated approval after reviewing the concrete package; no external execution has been initiated.',f'Owner approval was activated at {start}, expiring at {end} (exactly168hours), including checkpoint continuation. Runtime validity is enforced before start/resume and at safe query boundaries. No external upload or execution has been initiated.')
        path.write_text(text,encoding='utf-8')
        (OUT/'consolidated_execution_scope.md').write_text(f'''# Consolidated execution scope — OWNER APPROVED

Activated: {start}. Expires: {end}, exclusive. Seven days, including same-contract checkpoint continuation and all110 batches without repeated approval. Private transfer of5500 TRAIN queries,14166 TRAIN qrel rows and verified resources; maximum550000 unique CE pairs; free Kaggle GPU/CPU only; TRAIN features/replay/quality/Oracle; checkpointing and local import/integrity verification. No DEV/TEST, training, paid compute, Modal, external LLM, commit or push. The assistant must not upload or execute Kaggle.

Binding: final_upload_v1/execution_receipt.json with exact manifest, notebook, cohort, resource and source hashes. Receipt SHA256: {sha(upload/'execution_receipt.json')}. Runtime/transport hashes were refreshed for expiry enforcement; frozen scientific protocol and source spans remain unchanged. Native Kaggle execution remains unverified.
''',encoding='utf-8')
        atomic(OUT/'package_report.json',dict(input_bytes=sum(p.stat().st_size for p in upload.iterdir()),input_files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in upload.iterdir()},authorization_status=receipt['status'],activated_utc=start,expires_utc=end,native_kaggle_executed=False,local_inference_calls=0,external_uploads=0))
    allfiles={}
    for base in (BASE,OUT):
        for p in base.rglob('*'):
            if p.is_file() and not any(s.startswith('validation_extracted') or s=='__pycache__' for s in p.parts) and p.name!='artifact_manifest.json':
                allfiles[p.relative_to(ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p))
    atomic(OUT/'artifact_manifest.json',dict(status='PREPARED_NOT_EXECUTED',files=allfiles,excludes=['artifact_manifest.json self-reference','validation_extracted redundant verified copies','__pycache__'],mutable_after_owner_approval=['final_upload_v1/execution_receipt.json']))
    print('REPORTS_COMPLETE',input_bytes,'bytes;',saved['preserved_files'],'pre-existing files preserved')


if __name__=='__main__': run()
