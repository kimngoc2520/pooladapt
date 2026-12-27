# Improvement 3 - F7.7 release preparation

Live generation uses `f77-extractive-v1`: Groq selects up to three complete,
verbatim source sentences or abstains; the server never displays model-authored
paraphrases in this mode. Request/context binding, eligible selected document
membership and exact Unicode offsets remain mandatory. The previous policy
validated citation structure but trusted paraphrases, and 160-character quote
fragments could omit qualifications. Numeric, causal, entity and polarity
elaboration is avoided by construction in the displayed excerpts. Relevance,
answer sufficiency and the truth of a source still require review; no semantic
confidence score or independent human validation is claimed. Historical adapter
configurations and research algorithms are preserved.

Vercel preview setup (no project or public deployment created in F7.7):

- Repository `mth1805/pooladapt`, branch `experiment/pool-aware-reranking-router`.
- Root `improvement/improvement_3/ui`; preset Next.js; Node **24.x** pinned in
  package.json and lockfile; install `npm ci`; build `npm run build`; region iad1.
- Enable Fluid compute. Query route is Node with maxDuration 300 seconds;
  upstream timeout is 180 seconds plus one CPU-only reconciliation GET.
- The production build uses only tracked files inside the configured UI root.
  Outside-root Python/catalog access is local-development-only; hosted research
  reads the existing Modal CPU history endpoint. No outside-root build setting
  or model/data upload is needed.

Required server environment values and their source:

- `POOLADAPT_APP_ORIGIN`: exact canonical HTTPS preview domain chosen by owner,
  without trailing slash. Update it if the preview domain changes.
- `POOLADAPT_USERS_JSON`: owner-created invitation mapping as in ui/.env.example;
  each user gets a unique random password of at least 32 characters and a role.
- `POOLADAPT_BACKEND_MODE=modal`.
- `POOLADAPT_BACKEND_URL=https://mth1805--pooladapt-api-backend.us-east.modal.run`.
- `POOLADAPT_MODAL_KEY` and `POOLADAPT_MODAL_SECRET`: existing private server
  proxy connection, copied through Vercel's protected environment UI.
- `POOLADAPT_NEON_HISTORY=1`, `POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED=1`,
  `POOLADAPT_PROXY_TIMEOUT_MS=180000`.

Do not set AUTOMATED_VALIDATION on Vercel. Neon and Groq credentials remain only
in the existing Modal secrets; no NEXT_PUBLIC secret is needed. Authentication
uses invitation HTTP Basic over HTTPS; it creates no authentication cookie or
session signing secret. Same-origin JSON POSTs, trusted server identity, durable
Neon user/global quotas and owner-only administration remain enforced. After
configuring hosting, verify two-user isolation, canonical origin, cold start and
saved-result recovery on that actual host before sharing invitations. Normal
local startup remains the command in the earlier checkpoint below.

The 48 operating points, 40 historical aggregates, 86 statistical records and
SAGE's original **Calibrated — Experimental** measurements remain intact. The
Dashboard explicitly marks the calibration as historical when the overall source
hash differs. There is no new SAGE calibration or claim of current-runtime SLO
certification. Runtime source comparison with the actual F7.6 deployment manifest
shows 118/125 files unchanged, including all frozen retrieval/reranking/policy code.
Neon remains authoritative; rollback must preserve the ledger and all charges.

Official deployment constraints checked for F7.7:
[Node versions](https://vercel.com/docs/functions/runtimes/node-js/node-js-versions),
[function duration](https://vercel.com/docs/functions/configuring-functions/duration),
[build root](https://vercel.com/docs/builds/configure-a-build).
Compact final validation counts are in `results/improvement_3/f77.json`.

F7.7 frozen live validation: 8 executions through Playground, 2 extractive
outputs (4/4 source-supported excerpt units), 5 abstentions and 1 provider
failure. AI review found one overconservative abstention and one budget-limited
case with undetermined answerability. Groq: 5 attempts, 4 responses, known usage
5,346 input / 639 output tokens and $0.00113886 estimated cost; one attempt has
unknown usage. Neon retains 190 CE charges including 30 initialization probes,
2,160 conservative GPU seconds and $0.737568 reservations. Overall planning
projection including CPU/build/admission margins is $0.795; actual invoice is
unknown. The failed execution remains unknown in the ledger with its full CE
reservation retained. No new inference is needed to reopen these saved results.

---

# Improvement 3 - current entry point: Studio F7.1-F7.3

## Tai nguyen va bao tri (2026-12-25, dung truoc F7.4)

Các đường dẫn dưới đây tính từ repository root. Điểm vào hiện tại là README
này; không thay đổi protocol, kết quả khoa học hoặc trạng thái F7.1–F7.3.

- Runtime source: `agent/`, `adapters/`, `api/`, `resources/`, `cloud/`,
  `monitoring/`, `schemas/`, `ui/`; kiểm thử ở `tests/`, `ui/tests/`.
  `evaluation/`, `kaggle/`, `tools/`, `docs/` giữ vai trò tái lập và vận hành.
- Kết quả chuẩn: [F6](../../results/improvement_3/f6/report_vi.md),
  [AG5.5 closure](../../results/improvement_3/ag5/ag5_5_closure/),
  `ag5/ag5_5a_scifact_evaluation/`, `ag5/ag5_5bc_cpu_import_v1/`.
  Các nhóm AG1–AG4 và AG5 khác là bằng chứng lịch sử; không coi chúng là trạng
  thái runtime hiện tại. Giữ nguyên đường dẫn frozen của kết quả và ledger.
- Runtime SQLite local vẫn ở `results/improvement_3/ag4/local_demo/`;
  lifecycle/log ở `ag4/local_dev/`. Giữ installed dependencies và `.next/`
  đang phục vụ frontend. Không dời runtime chỉ để làm đẹp cây thư mục.

**Nguồn cấu hình hiện có:** `api/research_resources.py:ResearchSpec` và
`create_research_registry` là hợp đồng đăng ký; `resources/scifact_transfer.py:local_spec`
đọc `results/improvement_3/ag5/ag5_3a/resource_registration.json`.
`api/research_app.py` dùng `POOLADAPT_RESEARCH_CONFIG` và
`POOLADAPT_RESEARCH_STORAGE`; đăng ký không đồng nghĩa với initialize.
Không thêm registry thứ hai. `configs/ag3_local.example.json` chỉ là ví dụ.

- SciFact corpus: `data/scifact/corpus.jsonl` (8,106,566 byte).
  Cache dùng lại được: `results/improvement_3/ag5/resources/scifact_dense_gpu_v1/`
  (`embeddings.npy`: 7,961,216 byte; 5,183 × 384 float32, đủ 5,183 hàng).
  **Đăng ký local AG5.3A vẫn có `dense_cache: null` cho SciFact**; cache này
  đã kiểm chứng nhưng chưa được khai báo làm runtime local thật. Cloud transfer
  hiện chọn nó một cách tường minh; không sửa manifest lịch sử để giả định đã nạp.
- FiQA corpus: `data/fiqa/corpus.jsonl` (47,949,497 byte).
  Cache local đã khai báo: `results/cross_domain/fiqa_cache/dense/ff593e4df9933955dc3af83be0c3fa28ac7465f627e08c2e53593e734d506517/14140360f409a20890fbe0f01e9b58e9c661eb11289e947dd38a53777f13b99e/`
  (`embeddings.npy`: 88,532,096 byte; 57,638 × 384 float32, đủ 57,638 hàng).
  Không sao chép cache shared này vào Improvement 3.
- Hai cache trên đã qua `verified_inputs`: SHA256 của corpus/vector/ID, thứ tự
  document, model revision/files, L2 normalization theo block, title + space + text
  không strip và max length 256 đều khớp. Embedding SHA256 lần lượt là
  `7029349ba716ebf2ff31d353ee5cc0f49d2f02f1ec983e3e339520689af9915b` và
  `a86cdf362d651c446044c5f9b4df0af80a717e1a1e8180deff2490b101186a07`.
- Model lấy từ `local_snapshot` trong khai báo hiện có, không hardcode đường dẫn
  máy cá nhân vào runtime source. MiniLM `all-MiniLM-L6-v2` revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; CE `ms-marco-MiniLM-L-6-v2`
  revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Weights và tokenizer local
  đã khớp SHA256. `api/local_resources.loaded_model_reference` dùng chung metadata
  sau khi load thành công cho local và GPU; không thay đổi adapter Anchor/SAGE.

**Các bản khác:** `ag5_3b_modal/transfer/` là transport copy, không phải cache
local chuẩn. FiQA `results/cross_domain/fiqa_cache_complete/cache/` và hai bản
`results/pooladapt_router/fiqa/f1/validation_extracted*/.../resource/` trùng hash
với cache FiQA chuẩn (hai bản Router dùng chung hard link). Cache FiQA đuôi
`491c78c4054cfd80209ec7e9c483cbd4eb9c17af8f53ea7cf9455bb40ce1d101` có hash khác;
đây là checkpoint `INCOMPLETE` mới hoàn tất 4,352/57,638 hàng, không thay thế cho
cache đã khai báo. 5,500 query embedding tại
`results/pooladapt_router/fiqa/f2_f3/imports/run_v1/query_embeddings/` chỉ phục vụ
research. Checkpoint, CE evaluation cache và query embedding không được gắn vào
registry hay dọn theo tên file.

**Local và Modal:** PID backend đã quan sát dùng
`tests.fixtures:studio_registry` (FixtureDemo); frontend Next dùng proxy localhost.
FixtureDemo không nạp corpus embeddings; mặc định `start_local.ps1` dùng demo
fictional với model thật, không phải SciFact/FiQA. Không restart tiến trình trong
lần bảo trì này. `cloud/modal_app.py` khai báo app `pooladapt-api`, workspace
`mth1805`, environment `main`, resource version `pooladapt-modal-resources-v1`:
`pooladapt-resources` mount read-only `/resources`, `pooladapt-runtime` mount
`/runtime`. T4, 2 CPU, 8 GiB, scale-to-zero; source được đóng gói bằng allowlist.

Kiểm tra Modal chỉ đọc xác nhận app deployed/0 tasks; đủ corpus, embeddings,
ID/metadata và hai model/tokenizer trong Volume. Remote `registration.json`,
metadata, IDs và transfer manifest khớp hash local; SHA256 transfer manifest là
`160d90967ce20ec42d966e982e95e68d4b605012653f6df5e647a8401f65d1c8`.
Corpus/vector/weights lớn chỉ xác nhận path + size và manifest-reported hash,
chưa checksum lại nội dung remote; trạng thái `REUSABLE_PENDING_VERIFICATION`.
Runtime có `traces.sqlite3`, `dispatch.jsonl`, `readiness.json`,
`gpu_execution.json`, `cache_metadata.json`, `owner.lock`; chỉ kiểm tra hiện diện.
Không thấy persisted BM25 trong resource listing; quy trình hiện có dựng BM25
trong RAM khi owner initialize (`REBUILD_AT_RUNTIME`), chưa chạy bước đó.
Không có tài nguyên corpus/model nào được xác định là thiếu hoặc cần upload lại.
Deploy code tiếp theo có thể dùng lại Volume, nhưng không được coi là đã kiểm
chứng init/GPU. F6 Dashboard đọc aggregate local có kiểm hash; Modal allowlist
hiện chưa đóng gói `results/improvement_3/f6/`, nên dashboard cloud có thể rỗng.
Nếu cần cloud parity, đóng gói F6 `manifest.json`, `dashboard_aggregates.json`,
`statistical_results.csv`; thống kê F5 còn cần `manifest.json`,
`statistical_results.csv`, `ablation_diagnostics.csv` từ
`results/pooladapt_router/fiqa/f5/final/`. Đây là aggregate nhỏ có kiểm hash,
thuộc bước tiếp theo; không upload raw research hay tài nguyên lớn lần nữa.

### Historical archive and recovery

[Archive local](../../results/improvement_3/archive/ag5_history.zip) giữ 46 tệp
báo cáo/manifest/test evidence cũ với đường dẫn gốc và một `cleanup_manifest.json`
chứa SHA256; archive không được publish (đã được gitignore). Hash ZIP:
`78c26c0dfa3cba1c422c617d20dc074a933ce026d7ff6893d2c6f478442c349a`.
Ba lần operational validation được gom tại đây, gồm cả thất bại. AG5 giảm từ
42 xuống 16 nhóm; giữ các nhóm còn lại vì dependency và provenance.
Các link lịch sử bên trong frozen documents/manifests cần phục hồi trước khi dùng;
không viết lại hash hay đường dẫn trong chúng. Từ repository root:

```powershell
.\.f4-env\Scripts\python.exe -B -m improvement.improvement_3.tools.f6_maintenance history-verify
# Chỉ khi cần mở lại tài liệu cũ / chạy verification lịch sử:
.\.f4-env\Scripts\python.exe -B -m improvement.improvement_3.tools.f6_maintenance history-restore
```

Restore kiểm tra toàn bộ archive trước khi ghi, không ghi đè tệp khác nội dung,
không chạy nghiên cứu. Ba bản transport byte-identical được thay bằng hard link,
giữ nguyên đường dẫn `resource_upload_v1/fiqa_resources.bin` và hai
`full_cohort_v1/inputs*/checkpoint_previous.bin`; bản giữ lại và hash nằm trong
manifest của archive. Xem các package này là immutable. Nội dung logical không
đổi; giảm 284,288,778 byte dữ liệu tệp duy nhất, chưa tính allocation NTFS.
`npm test` nay chỉ in kết quả; muốn JUnit, đặt `POOLADAPT_TEST_REPORT_PATH` vào
thư mục tạm. Lần kiểm tra đầu của bảo trì đã ghi đè log JUnit generated cũ
`ag4/frontend_tests.xml`; chưa tìm thấy bản lưu để khôi phục log đó. Kết quả
khoa học, protocol và ledger không bị ghi lại.

### Second-pass cleanup and recovery (2026-12-25)

?? b? c?c b?n checkpoint gi?i n?n SciFact (phi?n ??u + cumulative) v? FiQA,
kh?ng b? d? li?u nghi?n c?u: m?i byte ?? kh?p archive g?c v? manifest/sidecar.
Gi? nguy?n compressed output, final metrics, per-query results, frozen source
packages, corpus/model/embedding, provider ledger v? database runtime. ?? x?a
98 database pytest ??ng, output pytest c?, UV download cache; gi? SDK ?? c?i.
Staging CPU ???c thay b?ng ch? d?n ph?c h?i t? package CPU g?c; m?t probe source
kh?c bi?t n?m trong archive l?ch s? hi?n c?. Kh?ng th?m report/source file m?i.

`cleanup_manifest.json` **b?n trong archive hi?n c?** ghi 287 ?nh x? ph?c h?i,
hash archive/member, m?t probe source ???c l?u v? danh s?ch disposable ?? x?a.
Kh?ng s?a immutable research manifests. Tr??c khi d?ng c?ng c? t?i l?p c?n c?c
th? m?c gi?i n?n ho?c `prepare_ag55bc_cpu`, ph?c h?i nh?m t??ng ?ng t? repo root:

```powershell
.\.f4-env\Scripts\python.exe -B -m improvement.improvement_3.tools.f6_maintenance recover-verify
.\.f4-env\Scripts\python.exe -B -m improvement.improvement_3.tools.f6_maintenance recover --group scifact-checkpoints
.\.f4-env\Scripts\python.exe -B -m improvement.improvement_3.tools.f6_maintenance recover --group fiqa-checkpoints
.\.f4-env\Scripts\python.exe -B -m improvement.improvement_3.tools.f6_maintenance recover --group cpu-staging
```

Ch? ch?y l?nh cho nh?m c?n d?ng; ki?m tra free space + 256 MiB d? ph?ng, hash
m?i member tr??c khi ghi, kh?ng ghi ?? t?p kh?c n?i dung, kh?ng ch?y evaluator.
Nh?m SciFact c?n kho?ng 1.29 GB; FiQA 2.60 GB; CPU staging 50.44 MB. C? th? d?ng
`--group` v?i `recover-verify` ?? ch? ki?m tra m?t nh?m. Mu?n ph?c h?i probe source
?? l?u c?ng c?c b?o c?o c?, d?ng `history-restore` ? tr?n. C?c l?nh ph?c h?i ch?
??c archive local, kh?ng inference, qrels evaluation, cloud ho?c c?i dependency.
Website v? Dashboard d?ng aggregate kh?ng c?n gi?i n?n checkpoint. C?c input
packages v1/v2 v?n gi? v? kh?c frozen source/manifest; kh?ng coi l? tr?ng theo t?n.

Studio now uses the current strategy metadata across its six existing routes.
Overview explains the selection pipeline; Playground has four primary methods;
Inspector links recorded candidates and source anchors; Agent Trace shows actual
rounds; Research Dashboard separates verified replay evidence/statistical families;
Monitoring separates logical work, attempts, cache reuse and unknown billing.
Historical IDs/defaults remain compatible. SAGE is Pending Calibration; PACE is
an offline adapted baseline. No F5/F6 result or frozen selection policy changed.

For local review without neural inference, first run `npm.cmd run build` inside
`ui/`, then from this repository root run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\start_local.ps1 -FixtureDemo -Production -NoBrowser
```

This opt-in uses the existing arithmetic test fixtures through the real FastAPI,
engine, canonical selector and existing local demo SQLite store. All such records
are labeled Demo/mock; they are not benchmark findings or physical neural latency.
Omit `-Production` for development after stopping the managed instance. The
existing `stop_local.ps1` stops only lifecycle-verified owned processes. The
original model-demo startup default remains unchanged; `-FixtureDemo` is required
for a no-neural-inference review. Generation is not offered in this review UI;
previously saved answers/usage remain readable. Live generation/cloud validation
remain separate work. No cloud initialization occurs from page navigation.

F6 completes controlled offline integration of the frozen F5 Anchor selector.
Engineering parity succeeds; adaptive Anchor does not establish an incremental
advantage over fixed strategies on the previously exposed cohorts.

- [Consolidated Vietnamese F6 report](../../results/improvement_3/f6/report_vi.md)
- [Metrics](../../results/improvement_3/f6/metrics.csv),
  [paired statistics](../../results/improvement_3/f6/statistical_results.csv),
  [frozen protocol](../../results/improvement_3/f6/config.json),
  [manifest and cleanup inventory index](../../results/improvement_3/f6/manifest.json)
- FiQA DEV: Fixed Anchor20 = **0.391185 / 20 pairs**; Anchor Agentic cap100 =
  **0.382276 / 51.86 mean pairs**. SciFact VALIDATION: Fixed Prefix20 =
  **0.754349 / 20 pairs**; Anchor Agentic cap100 = **0.745190 / 47.346 pairs**.
  These adaptive points are dominated by static references in point estimates.
- FiQA Fixed Anchor10 versus Prefix10: delta **+0.026966**, Holm12 **0.001200**.
  No primary adaptive Anchor-versus-Prefix contrast passes the frozen F6 rule.
  This is exploratory integration evidence, not independent confirmation or
  an algorithmic novelty claim.

The maintained flow is existing retrieval â†’ request-local frozen selection
ordering â†’ existing bounded state machine/CE cache/ledger â†’ existing evidence
gate. `FrozenAnchorSelector` in `adapters/selector.py` imports the canonical
PoolAdapt Router implementation; no copied or retuned Anchor algorithm.
`AutoStoppingPolicy(stability_only=True)` is shared by Prefix Agentic and
PoolAdapt Agentic. `adapters/retrieval.CachedPoolRetriever` is the shared offline
pool adapter; the historical `evaluation.auto_replay.ReplayRetriever` import
remains compatible.

Opt-in API strategies: `ANCHOR` (fixed_k10/20/50), `PREFIX_AGENTIC`, and
`POOLADAPT_AGENTIC`. Existing S0/S1/S3/AUTO/AUTO_STABILITY and defaults are
preserved; S2/S4 remain disabled. Fixed Prefix also accepts optional fixed_k.
`/strategies` distinguishes experimental/research/historical/unavailable states;
Anchor availability requires compatible preloaded pinned dense resources.
PACE-EF is a verified research adaptation exposed through aggregate results;
SAGE remains unavailable for real execution pending a compatible physical latency
profile and accepted policy/SLO operating point; the fixture adapter is executable. The local `/experiments` catalog reads only checksummed,
sanitized F6 aggregates after manifest status COMPLETE.

F6 replay allows10 rounds/24 actions for cap100. Default live service caps
(5 rounds/20 actions) remain unchanged and may stop before the requested pair
cap. UNKNOWN evidence never authorizes generation. No production strategy
promotion, deployment, model inference, provider call, training or TEST access
was performed.

For an isolated offline reproduction with the frozen config and existing inputs,
use `.f4-env/Scripts/python.exe -B -m improvement.improvement_3.evaluation.f6
--temp <outside-repo-temp>`. It refuses to overwrite existing results. Run
regression through `tests.run_offline_tests` with `-B`, `-p no:cacheprovider`
and temporary output paths; use already installed/cached dependencies only.
Existing `start_local.ps1`, `stop_local.ps1` and `start_cloud.ps1` remain the
execution entry points. Do not launch them as part of an offline replay:
local demo startup initializes models, and cloud execution is separately gated.

Cleanup removed only disposable npm download/index cache under
`results/improvement_3/ag4/npm-cache/_cacache` (2,252 files,761,616,498 bytes).
Installed dependencies, browser assets, weights, scientific caches, Kaggle
deliverables, provider/approval ledgers and final historical evidence remain.
The startup cache path is disposable and npm recreates it. Historical docs are
retained for unique provenance; exact prior source and cleanup records are in
the compact F6 provenance archive. F7.0 prepares baseline metadata and calibration interfaces; F7.1 visual work and
live validation remain separate. F6 makes no GPU latency or monetary claim.

## F6.6 / F7.0 maintained interfaces (2026-12-22)

F6.6 removed the inactive `.next/` tree (479 files, 251,992,805 bytes) and
`ui/tsconfig.tsbuildinfo` (223,726 bytes). Typecheck regenerates disposable
types/build metadata; these are removed again after verification. Installed
dependencies and all historical research evidence are retained. Only two new
source/test files were needed: `adapters/sage.py` and `tests/test_f7.py`.

Maintained runtime source lives in `adapters/`, `agent/`, `api/`, `monitoring/`,
`resources/`, `cloud/` and `ui/`; tests live in `tests/` and `ui/tests/`.
`evaluation/`, `kaggle/`, `tools/`, dated protocols and Router R1-F5 scripts are
historical research/reproduction entry points, not live API handlers. Keep their
separate frozen protocols and authorization gates. Existing shared retrieval,
ranking metrics, `CachedPoolRetriever` and canonical Router Anchor remain reused;
no historical wrapper or report was deleted without dependency/provenance proof.
The Gemini lifecycle test now delegates to the shared provider lifecycle fixture;
its legacy entry point remains compatible. Lifecycle tests write an artifact only
with explicit `-OutputPath`, avoiding overwrites of historical evidence.
`node_modules/`, `.next/`, bytecode and outputs under `results/` are not research
source. Preserve installed dependencies, private ledgers, embeddings, CE caches,
model transfers, runtime databases and original checkpoints locally.

Local launch/shutdown (only when model initialization is authorized):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\start_local.ps1 -NoBrowser
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\stop_local.ps1
```

Python 3.11 uses existing model dependencies and `requirements-ag3.lock.txt` for
the isolated API dependencies. Frontend requires Node >=24 and the installed
`ui/package-lock.json` resolution; use `npm.cmd` on Windows. Offline verification:

```powershell
$env:PYTHONPATH="$PWD/results/improvement_3/ag3/runtime_deps;$PWD/.venv/Lib/site-packages"
.\.f4-env\Scripts\python.exe -B -m improvement.improvement_3.tests.run_offline_tests improvement/improvement_3/tests -q -p no:cacheprovider
# In improvement/improvement_3/ui: npm.cmd run typecheck; npm.cmd run lint; npm.cmd test
```

`start_cloud.ps1` and `cloud/modal_app.py` remain the protected Modal entry points.
F7.0 changes packaged source only; it does not redeploy or assert that any remote
instance has this source. Cloud resource identity/billing gates remain intact.

| Surface | Methods and stable IDs | Availability |
| --- | --- | --- |
| Playground | Fixed Prefix-K `S0`, Full Reranking `S1`, Anchor Selection `ANCHOR`, PoolAdapt Agentic `POOLADAPT_AGENTIC` | Conditional on registered resources; Anchor needs pinned preloaded vectors |
| Research Dashboard | Playground methods plus Prefix Agentic `PREFIX_AGENTIC`, PACE-adapted (PACE-EF) `PACE_EF`, SAGE-adapted `SAGE_ADAPTED` | F6 offline aggregates where present; PACE has no live adapter; SAGE awaits calibration |
| Historical aliases | `S2/S3/S4`, `AUTO`, `AUTO_STABILITY` | Preserved; S2/S4 disabled; no default change |

`GET /strategies` adds display/selection/budget/resource/provenance metadata and
surface lists, keeping query enums and schema version compatible. `available`
means live executable in that resource registry; `offline_results_available`
means verified local aggregate evidence. No SAGE result is synthesized.
`GET /experiments` decorates PACE labels in memory, preserving artifact hashes,
method IDs and frozen metric values. Existing UI plots show PACE's adapted label.
Budgets are fixed K10/20/50 for Prefix/Anchor, full100, adaptive cap20/50/100 for
the controlled research protocol; live round/action limits still apply.

PACE audit: `src/baselines/pace_ef.py:evidence_frontload` greedily maximizes
IDF-weighted per-term maximum BM25 evidence, with min-max RRF relevance. Requires
query terms, corpus IDF/avgdl and title+text BM25 term factors. It orders the full
pool once; `select_prefix` enforces K. Ties use original RRF rank then ID, making
input permutation irrelevant. No SPLADE-v3, soft-anchor refinement or
pressure-adaptive budget is reproduced. F5/F6 selections and metrics stay frozen.

SAGE audit: the [original paper](https://arxiv.org/html/2608.08237v1) describes
retrieval features, a RandomForest budget classifier, offline latency/quality
oracle and held-out calibration, choosing passages for generation. Its grid and
EM/end-to-end objective differ from this project's CE-budget/nDCG adaptation.
The paper's training description is internally inconsistent (RandomForest in
IV-B versus Adam/early stopping in V-E); we do not resolve that by inventing a
reproduction. No runtime feasibility-mask claim is attributed to the paper.

`src/baselines/sage_slo.py` stays unchanged: grid10/20/30/50/100,
TRAIN feature validation, class-probability logits, temperature/bias, smaller-K
ties and RRF prefix. `adapters/sage.py` adds explicit `SLOConfig`,
`LatencyProfile`, deterministic feasibility masking and sanitized reason traces.
Inject model logits; no pickle is loaded and no policy is trained. Input elapsed
includes queue/retrieval/embedding/policy time. Remaining time is the minimum of
SLO-minus-elapsed and actual deadline; a post-CE reserve is subtracted before
checking each K against both pair budgets and pool size. No feasible K, absent
policy/profile or invalid telemetry means budget0/abstain without CE. Recheck the
cooperative ledger immediately before dispatch; this cannot cancel in-flight
GPU work or guarantee a tail-latency SLO.

Profiles require all five operating points, >=20 observations per K, monotonic
positive physical CE estimates, provenance, and exact hardware/model revision/
preprocessing/batch/concurrency/dataset/source identity, platform, runtime versions,
precision and model ID. Synthetic fixtures are
explicitly rejected outside fixture mode. Existing phase2 sanity calibration
(T1/lambda0, meanK10) is not an accepted operating point. F5/F6 selection/replay
latencies lack physical CE/E2E measurements. Older Kaggle T4 batch events and
Modal service measurements have different hardware/runtime/cache scopes and no
complete compatible five-K profile. CPU replay is never a physical GPU proxy.
Still missing: accepted policy artifact and feature/schema identity, explicit
owner SLO/reserve, exact-runtime physical profiles, queue/load provenance and
held-out SLO validation. SAGE is implemented and fixture-tested, not empirically
validated or enabled live; target datasets are not claimed as supported results.

`monitoring.metrics.InferenceMeasurement` is an opt-in context-manager interface
for later calibration. It records `perf_counter_ns` stage timing, optional CUDA
synchronization at both boundaries, GPU memory, pair/cache/deadline accounting,
and explicit missing stages. Inject `torch.cuda.synchronize` and
`torch.cuda.memory_allocated`; reset/capture peak memory separately if needed.
The existing `BoundedGPU` already synchronizes physical batch inference. Runtime
service/engine timers use `perf_counter`; legacy `RemainingTime` accepts an
explicit clock and retains monotonic-default compatibility on Python3.11 Windows.
Historical telemetry is unchanged. Retrieval includes query embedding, so their
nested durations must not be added. External network and frontend timers must be
measured independently; do not infer either from backend duration. CE replay and
warm CE-cache timings cannot enter a physical warm-model/cold-cache profile.

### Bounded calibration proposal - prepared, not authorized or executed

Reuse the existing protected single-writer Modal owner, pinned models,
`BoundedGPU`, pair ledger and immutable corpus-only resource declarations. Use
three public synthetic query/passage fixtures (short, medium and maximum admitted
token lengths), each with 100 unique document IDs; no benchmark queries/qrels or
TEST access. Fixtures verify measurement plumbing only. A deployable SciFact or
FiQA profile later needs a separately authorized representative non-TEST cohort
on that corpus; synthetic estimates cannot enable either dataset automatically.

One T4 container, configured 2 CPU / 8GiB, concurrency1, CE batch8, max length256,
float32, no generator/provider, no retries. One cold initialization/request at
K100, then one warmup per K, then 3 fixtures x 5 budgets x 20 repetitions x
2 CE-cache states = 600 measured requests; total **606 requests**. Required K are
10/20/50/100; include **K30** to cover the unchanged historical SAGE grid without
interpolation. Bypass CE-cache lookup with a fresh request namespace for each
cold-cache trial; replay the identical selection for its warm-cache pair. Warm
cache must show zero attempted CE pairs. Bound physical attempts to **12,910**
(12,600 measured cold-cache +210 warmups +100 initialization); no retry. Label
warmups/cold initialization separately and exclude both from profile quantiles.

Record retrieval, query embedding, selection, CE, policy, backend, E2E, client
network and frontend durations; cold/warm model and CE-cache state; CUDA device/
versions/batch/precision/token lengths; GPU memory/peak; logical/unique/attempted
pairs, cache hits and deadline violations. Missing network/frontend measurement
stays null with its scope stated. Use `InferenceMeasurement.stage` around real
operations and synchronized CE execution, not a cache replay wall clock.

Estimate **10-20 minutes**, stop dispatch at 1,200 seconds and reconcile uncertain
work without retries. Verified public [Modal rates](https://modal.com/pricing)
on 2026-12-22: T4 $0.000150/s, CPU $0.0000131/core/s,
RAM $0.00000222/GiB/s. Conservative 2-core allocation gives $0.00019396/s:
**$0.116376-$0.232752 compute**, or **$0.2443896** including a 60-second idle tail
at the maximum. This is an estimate, excluding image build, storage, network and
workspace-specific billing; reverify actual allocation/rates/credit before a
future release. No cost has been incurred by this preparation.

Acceptance: exact identities and counts; finite synchronized timings; no 15.625ms
quantization; complete stage/missing flags; no budget overrun, duplicate dispatch,
cache-as-inference contamination or secret/query persistence. At least20 valid
cold-cache samples per fixture/K; inspect violations and monotonicity, rejecting
incompatible/noisy profiles rather than silently interpolating or fitting them.
This small workload is a calibration plumbing pilot, not P95-SLO validation.
Freeze SLO/reserve and a representative held-out load protocol before enabling
SAGE; tail guarantees require more evidence. F7.1 frontend work can start with
these explicit availability states while live validation remains blocked.

## Historical status entries

The dated entries below are preserved history. Read current status from F6 and
the final reports, rather than treating an old pending/deployment note as live.

AG5.4B: experimental AUTO implemented; exploratory replay does not support the pool-aware rule over simpler baselines. See [v2 proposal](docs/ag5_4b_auto_protocol.md). TEST remains locked; no AUTO deployment or AG5.5 execution.

AG5.4: offline implementation ready for owner review. See [protocol proposal](docs/ag5_4_protocol_freeze.md) and [Studio / AG5.5 commands](docs/ag5_4_execution.md). TEST remains locked; lifecycle changes are not yet deployed.

# Improvement 3: PoolAdapt agentic system and PoolAdapt Studio planning

AG5 status amendment (2026-12-14): AG5.1B COMPLETE; AG5.2
DEFERRED_PENDING_IMPROVEMENT_2C; S2/S4 remain unavailable. AG5.3A adds research
resource factories and registration states; real corpora are not operational yet.
See [AG5.3A amendment and execution boundaries](docs/ag5_3a_resource_registration.md).
Historical planning and implementation entries below remain preserved.


## AG5.1B generation provider status

**Current configured provider: Groq (`openai/gpt-oss-20b`, low reasoning), external
generation disabled by default.** Strict JSON, grounding/citation validation and
existing usage/cost/latency contracts are integrated; the Groq fictional workflow
smoke awaits separate approval. Gemini is an explicit optional provider with no
automatic fallback. See [Groq configuration and approval bounds](docs/groq_configuration.md).
The Gemini notes below describe the prior integration; all its attempts are retained.

Concrete `gemini-3.6-flash` Developer API transport and minimal Playground usage/
cost display are implemented for offline verification. **Real-provider validation
is pending the authorized Gemini 3.6 smoke in the owner terminal; external generation remains disabled by
default.** No model substitution, Search or external tools. See
[Gemini configuration, bounds and approval payload](docs/gemini_configuration.md).
Existing AG5.0/AG5.1A work, evidence-only mode and S2/S4 restrictions remain.

## AG5.1A generation status

Grounded generation is implemented through the existing injectable transport and
FastAPI flow and verified with synthetic offline fixtures. Request/evidence context
binding, optional exact citation spans, safe failures and separate token/cost/
latency accounting extend the AG3 boundary. Evidence-only remains the default;
S2/S4 remain unavailable pending genuine Improvement 2B artifacts. No real provider,
model or current price is selected, and no external generation call is authorized
by this status. AG5.1 overall remains pending AG5.1B real-provider validation.

See [generation configuration and accounting](docs/generation_configuration.md),
[AG5.1B instructions (not executed)](docs/ag5_1b_provider_smoke.md), and the local
[AG5.1A report (archived; recovery above)](#historical-archive-and-recovery). PoolAdapt Studio
v0.1 stays unchanged; optional monetary estimates are in additive backend generation
accounting while AG4's legacy monetary fields remain null. Synthetic answers and
synthetic tariff arithmetic are functional test evidence, never research results.

**PoolAdapt Studio v0.1 (Functional MVP), accepted COMPLETE for local development.**

**AG1 design preserved; AG2 engine and AG3 local backend implemented.
AG4.0 web planning COMPLETE; AG4.1–AG4.7 implemented and verified locally;
AG5 pending research integration.**
Research: candidate-level selective reranking for large candidate pools in
Agentic Hybrid RAG. The question is whether bounded orchestration can control
cost, latency and output quality in practical usage, not whether an agent or
adaptive allocation has already demonstrated superiority.

## AG4.0: PoolAdapt Studio specification

The approved frontend direction is **Next.js App Router + TypeScript + Tailwind
CSS + shadcn/ui**, replacing the provisional AG1 Streamlit/Plotly proposal.
Use Lucide React, Recharts, TanStack Table/Query, React Flow and Zod, with
Vitest/Playwright; retain FastAPI, the existing Python state machine and local
AG3 trace store. At AG4.0 no frontend project or dependencies had been initialized.
The approved root, now implemented, is `improvement/improvement_3/ui/` in this repository.

Planning documents (authoritative for future frontend work):

- [Product specification: six pages and all 17 visualizations](docs/web_product_specification.md).
- [Frontend architecture, environment and dependency recommendations](docs/frontend_architecture.md).
- [Verified AG3 API contract and proposed minimal extensions](docs/frontend_api_contract.md).
- [AG4.1–AG4.7 file-level roadmap and acceptance plan](docs/ag4_implementation_plan.md).
- [AG4.0 completion report](../../results/improvement_3/ag4/ag4_planning_report.md).

Pages: Overview, Playground, Candidate Inspector, Agent Trace, Experiments and
Execution Logs. Completed traces/budget/latency can use existing APIs; complete
durable candidate inspection, request history and richer operational metrics
need proposed additive metadata extensions. Offline charts wait for approved
verified aggregates. S2/S4 and genuine learned scores remain unavailable pending
Improvement 2B integration. Evidence-only mode never implies a generated answer.

Node 24.18.0 and npm 11.16.0 are available; use `npm.cmd` under the current
PowerShell policy. AG4.0 changed documentation only, preserved uncommitted AG3
work and performed no inference, installations, benchmark access or deployment.
The AG4.0 baseline was subsequently approved and implemented. See the current
AG4 status below; the planning statements above describe the historical freeze.
Historical AG1 source references below remain historical; frontend planning
supersedes only their provisional UI/stack proposals, without rewriting them.

## AG4: local PoolAdapt Studio application

From the repository root in PowerShell, start the existing authorized fictional
demo and frontend (installed dependencies and pinned local models are required):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\start_local.ps1
```

The script waits for FastAPI readiness on port 8000, starts Next.js on port 3000,
verifies the frontend health proxy, then opens the default browser. It downloads
nothing and installs nothing. Use `-NoBrowser` to skip opening the browser, or
`-TimeoutSeconds 600` for slower model startup (default: 300 seconds per service).
Scripts resolve paths relative to themselves, so they also work from other directories.

To shut down the processes started by these scripts, including their children:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\improvement\improvement_3\stop_local.ps1
```

Process identities (PID, creation time and executable), logs and the lifecycle lock
live in `results/improvement_3/ag4/local_dev/`. Keep `processes.json` until shutdown.
`-ExecutionPolicy Bypass` applies only to the launched PowerShell process; it
allows these local scripts under this machine's existing restrictive policy
without changing the user or machine execution policy.
Duplicate starts leave managed processes running; use stop then start to restart.
Startup failures clean up owned processes. Concurrent start/stop operations are
rejected. Process-tree and port inspection must be available to the current user.
An existing manually started server is not adopted: occupied ports are reported
as conflicts, and unrelated Python/Node processes are never stopped. Stop those
manual servers from their original terminal before switching to these scripts.
Successful shutdown releases ports 3000/8000; any unrelated listener is reported
and left running. The scripts use the same offline demo environment and commands
documented in [the UI README](ui/README.md), with no research-policy changes.

All six routes are implemented in `ui/`: Overview, Playground, Candidate Inspector,
Agent Trace, Experiments and Execution Logs. All 17 visualization components exist;
V01–V08 and V14–V17 consume recorded execution metadata, with unknown/missing values
preserved. V09–V13 have functional chart components and honest empty states because
the approved aggregate catalog is empty. No benchmark result is fabricated.

Additive backend capabilities: per-corpus readiness; HMAC candidate sidecars captured
during execution; GET `/inspection/{request_id}`; bounded GET `/requests`; operational
action/budget/cache/timestamp metadata; read-only GET `/experiments` and
`/experiments/{id}`. Existing five AG3 endpoints and strict trace schema remain
compatible. No raw query, passage or answer was added to durable logs.

The frontend uses app-root submission protection, no POST retry, GET-only navigation,
runtime Zod validation, a server-side local route allowlist, bounded polling and
transient result caching. S2/S4 and real external generation remain unavailable.
Pair-cache reuse is measured; model/index cold-warm lifecycle remains unknown.

Use [UI startup and dependency instructions](ui/README.md). Actual tests, five-case
real offline-model browser smoke, screenshots, source hashes and limitations are
in [AG4 report](../../results/improvement_3/ag4/ag4_report.md) and
[manifest](../../results/improvement_3/ag4/manifest.json). The checkpoint includes
reviewed lightweight sanitized verification copies; runtime artifacts remain ignored.
AG3 and AG4.0 checkpoints are preserved in history. AG5 and cloud deployment were not
started. No benchmark queries/qrels, shared research caches or external LLMs used.

Source inspected: `328355c1e34f318d0ff0d0c2f0553d6ab6b19913`, branch
`mth/imp3_agentic_system`. The requested `D:/NAM 4/pooladapt-3` did not exist;
the user explicitly authorized the clean `D:/NAM 4/pooladapt` checkout instead.
No new worktree was created or teammate worktree inspected.

Start with [architecture](docs/architecture.md), then the authoritative
[integration contracts](docs/integration_contract.md) and
[policy/budget semantics](docs/agent_policy_design.md). Supporting documents:

- [Verified repository interfaces and dependency limitations](docs/repository_integration_analysis.md).
- [AG1–AG5 implementation roadmap](docs/implementation_plan.md).
- [RQ6 evaluation design and acceptance criteria](docs/evaluation_protocol.md).
- [API, UI and observability](docs/api_ui_design.md).
- [Proposed configuration](configs/agentic_config.yaml) and
  [trace schema](schemas/execution_trace.schema.json), both design artifacts.
- [AG1 report](../../results/improvement_3/ag1/ag1_report.md) is located at
  repository-root `results/improvement_3/ag1/ag1_report.md` (not a runtime result).

Fixed Budget + Fixed Prefix-K is the first real strategy. Fixed Budget + Learned
Selector is a separate plug-in combination, pending a genuine frozen artifact.
Adaptive budgets are optional, experimental, and disabled initially. Existing
controller/H4 findings do not justify accepting either as a replacement and do
not establish that all adaptive methods fail. Improvement 2B remains independent;
neither trained scorers nor unavailable deployment artifacts are invented here.

FiQA Task A completion evidence is reused as historical provenance, not rerun.
No shared cache is copied or modified. Machine-local resource overrides are
required before later implementation; benchmark queries/qrels and SciFact TEST
remain outside AG1. During AG1 no installation, model loading, inference,
training, CS4/CS5, commit, push or merge was performed.

## AG2 implementation

`agent/` contains typed request state/actions, an atomic request ledger, the
deterministic policy, observable evidence gate and orchestrator. `adapters/`
reuses preloaded BM25/dense retrieval, existing RRF/features, real fixed-prefix
selection and CE inference. `monitoring/trace.py` provides HMAC-filtered traces,
memory storage and exclusive request-owned JSONL storage. `tests/` contains only
clearly labeled synthetic fixtures and focused tests; no fixture is a trained
model or production strategy. No original `src/` implementation was duplicated
or modified. This scoped layout follows the AG2 request rather than moving AG1
or changing another improvement's code.

Working paths: S0 static prefix; S3 bounded prefix orchestration; S1 full rerank
only with a 100-document pool and sufficient admitted budget. S2/S4 reject absent
genuine frozen learned artifacts. Future selector/controller adapters are
independent; their presence is not proof of completed model integration.

There is no external generation provider. A sufficient evidence gate returns
`status="evidence_only"`, `answer=None`; insufficient/unknown evidence abstains.
The default rule has no approved threshold and returns UNKNOWN for otherwise
usable evidence. A caller can explicitly configure the provisional lexical
coverage rule; it is not a calibrated correctness probability or tuned result.
No default threshold was written back into the AG1 configuration.

```python
from pathlib import Path
from improvement.improvement_3.agent.state import EngineConfig
from improvement.improvement_3.agent.orchestrator import AgentEngine

# preloaded_hybrid / preloaded_ce are explicit caller-owned resource adapters.
# Resource loading, corpus indexing and model downloading are not request actions.
settings = EngineConfig.from_ag1(
    Path("improvement/improvement_3/configs/agentic_config.yaml"),
    allow_cooperative_deadlines=True,
)
engine = AgentEngine(preloaded_hybrid, preloaded_ce, config=settings)
result = engine.run("a permitted user query", strategy="S0")
# Default unapproved evidence rules abstain; no answer is fabricated.
```

Deadlines are **cooperative**: pre/post-stage monotonic checks, no subsequent
work after timeout, and late outputs discarded. In-flight synchronous model
calls cannot be interrupted. Hard mode is rejected; loading the AG1 design's
hard-worker requirement needs explicit cooperative opt-in. Atomic pair/action/
iteration caps are enforced. Deployment-wide queues, process cancellation and
provider/token execution remain AG3 prerequisites, not implemented services.

Reranker cache misses go to adapter-owned memory, never shared scientific files.
Pair identity includes exact active query and actual CE document text plus a
corpus/model/preprocessing namespace. Logical, unique, attempted, successful and
uncertain pairs are distinct. Cache hits are tracked separately in the ledger
and `result.usage`; unchanged AG1 trace budgets expose logical/attempt counts
from which hit counts are derivable for this no-hidden-retry implementation.

AG1 trace structure is preserved. Evidence-only completion uses `COMPLETED` /
`EVIDENCE_SUFFICIENT` internally and never `ANSWER_COMPLETE`; this is the explicit
AG2 evidence-only extension. End-to-end AG2 timing ends at trace assembly and
excludes final persistence; full API/service latency is not yet implemented.
Memory traces are not durable; JSONL access-ID matching is not service
authentication. HMAC keys are ephemeral to the engine instance. Structural
checks cover the schema vocabulary; optional full `jsonschema` validation is
used only if already available. No package is installed automatically.

Run the focused suite in an existing compatible environment:

```bash
python -B -m pytest improvement/improvement_3/tests -q -p no:cacheprovider
```

The optional `tests/smoke_local_models.py` uses existing pinned offline weights
and 100 handcrafted documents only, never dataset files. See repository-root
`results/improvement_3/ag2/ag2_report.md` and `manifest.json` for actual test and
model-smoke outcomes, deviations, examples and remaining limitations. No AG2
benchmark quality/cost improvement, API/UI readiness or learned-model completion
is claimed.

## AG3 local backend

AG3 adds opt-in **same-pool incremental selection**. S3 starts with Prefix-K,
assesses intermediate CE results, then selects only previously unreranked rows.
The original selector interface receives aligned remaining rows/features with
original RRF ranks; a future genuine 2B selector can implement that interface.
Compatible CE scores merge across rounds into one CE tier, sorted by CE score,
then original RRF rank and ID. The unscored tail stays in RRF order. No CE/RRF
score-domain mixing, duplicate pair selection or unnecessary CE recomputation.
Rewritten queries reset the active score view and use distinct pair keys.

Incremental behavior is disabled in `EngineConfig()` for AG2 compatibility and
explicitly enabled by the AG3 service. Selection, retrieval, action, logical-pair,
new-attempt and monotonic deadline limits are cumulative across the request.
Optional owner-enabled/client-permitted full fallback scores only the remaining
pool (e.g. 10+90), subject to actual cache-aware admission. A non-grid remainder
is recorded as its actual size. AG1 design/config/schema and AG1/AG2 historical
reports remain untouched; `ag3_trace_extension.json` documents the additive trace
version/reasons. This is an engineering capability, not evidence of quality gains.

The five endpoints are `POST /query`, `GET /trace/{request_id}`, `GET /metrics`,
`GET /strategies` and `GET /health`. S0, S1 (100 rows and adequate budget), and S3
are available for registered resources. S2/S4 explicitly reject absent genuine
learned artifacts. Default evidence rules remain UNKNOWN until the owner supplies
an explicit evaluator. No evidence threshold was tuned or approved by AG3.

Install the isolated API layer only after approval. For the current checkout the
approved installation used `uv` because `.task-report-env` has no pip:

```powershell
uv pip install --python .task-report-env/Scripts/python.exe --target results/improvement_3/ag3/runtime_deps -r improvement/improvement_3/requirements-ag3.lock.txt
$env:PYTHONPATH='results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
$env:PYTHONDONTWRITEBYTECODE='1'
& .task-report-env/Scripts/python.exe -B -m improvement.improvement_3.api.serve
```

The same lock can be installed with `python -m pip install --target ... -r ...`
using an existing compatible interpreter with pip. The research environment's
model packages are reused, not replaced. No Streamlit/Plotly is installed.
Pinned API versions are recorded in `requirements-ag3.txt`; exact isolated
transitive versions are in `requirements-ag3.lock.txt`.

The default application has no corpus: `/health` is live but not ready and
`/query` rejects unavailable resources. No benchmark loader or synthetic demo is
silently substituted. Register owner-initialized resources once with a trusted
local factory, then start with `--resource-factory your_local_resources:create_registry`:

```python
from improvement.improvement_3.api.dependencies import CorpusResources, ResourceRegistry

def create_registry():
    # Obtain preinitialized owner resources here, once per lifespan.
    # Their construction/cache verification is explicit, never a /query action.
    return ResourceRegistry({'local': CorpusResources(preloaded_hybrid, preloaded_ce)})
```

`api/local_resources.from_verified_cache` also accepts an already initialized
BM25 object/corpus, owner-supplied pinned model specifications and cache path.
It reuses Task A's `verify_dense_cache`, `dense_model` and `hydrate_dense` without
document re-encoding. Missing/incompatible caches raise; they never start
preparation. Supply shared resource roots to `create_app(..., shared_roots=...)`
to guard deployment storage. The example local settings file contains placeholders,
not private paths or credentials. It is documentation, not an automatic loader.
The full FiQA index/cache route was not executed in AG3; use an appropriately
provisioned environment and separate authorization for benchmark work.

Example request (engineering caps may only reduce server limits):

```json
{"query":"a permitted user question","corpus_id":"local","strategy_id":"S3",
 "limits":{"logical_ce_pairs":30,"ce_attempt_pairs":30,"selection_rounds":3},
 "generation_mode":"evidence_only","allow_fallback":false}
```

The response includes evidence, candidate score columns, round selections,
actions/reasons, actual usage, timings, evidence verdict and identity/provenance.
`evidence_only`, `answered`, `abstained`, `failed` and `timed_out` are distinct.
Validation errors are 422; inactive capabilities 409; resource/admission failures
503; cooperative timeouts 504. Unknown/insufficient evidence never generates an answer.

Evidence-only mode requires no LLM. The optional provider-neutral structured JSON
gateway requires both explicit owner authorization and a configured generator;
API clients cannot enable it. Credentials come from an environment variable name,
never source, query bodies or traces. Retrieved text is untrusted data; no tools
are executed. Output is bounded, late/error/invalid responses are discarded, and
citation IDs must belong to supplied evidence. Membership is not factual or
faithfulness verification. Unknown tokens/cost stay null; there are no invented
usage estimates. External answer generation remains **PENDING, not called**.

Models/retrievers/cache live across requests. A process-wide single-flight limiter
rejects excess work immediately, covering retrieval and CE/GPU use. The slot is
held until an uncancellable synchronous call really returns. Deadlines are
cooperative, not hard cancellation; HTTP timeout does not cancel remote compute.
Run one worker on **127.0.0.1**. This localhost development service has no multi-user
authentication; request IDs and host/origin checks are not authentication. Remote
deployment needs authorization, process isolation/cancellation, distributed
admission, durable secret/key management, quotas and retention controls.

SQLite stores AG2-style privacy-filtered engine traces plus a separate AG3 service
envelope. The engine trace describes evidence completion; the envelope records
generation and service outcome. Raw queries, passages, answers, citation text,
keys and provider exception strings are not persisted. Trace IDs/documents are
HMAC-filtered; ephemeral per-engine keys do not provide stable cross-request/raw
content recovery. Default raw evidence is returned only in the live response.
Storage rejects foreign SQLite files/shared resource roots; persistence failures
never report durable success. Trace retention/quotas remain deployment work.

Metrics report observed pairs/cache hits/rounds/retries/fallbacks/errors, budget
utilization and latency P50/P95 with sample/missing counts. Populations separate
mock, illustrative and measured records and can filter by strategy. The window
is the last 10,000 persisted service observations; pre-admission rejections are
separate process-local counters. Unlabeled quality and monetary cost are unavailable.
End-to-end timing covers admission through engine persistence and generation,
excluding final metrics commit, response serialization and transport. Unexecuted
stages stay null. These are service observations, not RQ6 performance conclusions.

Run regression/API tests in the approved environment with:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& .task-report-env/Scripts/python.exe -B -m pytest improvement/improvement_3/tests -q -p no:cacheprovider
```

The optional real-model API smoke is
`python -B -m improvement.improvement_3.tests.smoke_api_local_models`.
It uses existing offline weights, 100 handcrafted documents and an invented query,
with a disclosed smoke-only observable evidence gate. It is an in-process ASGI
check, not benchmark evaluation or external answer generation. Actual outcomes,
test counts, examples, file hashes and AG4 prerequisites are recorded in
`results/improvement_3/ag3/ag3_report.md` and `manifest.json`.


### F7.4: live Modal retrieval and independent owner safeguards

Checkpoint `53d1c8d` preserves F7.1?F7.3 and cleanup. The live implementation
reuses `mth1805/main/pooladapt-api`, `pooladapt-resources` (read-only),
`pooladapt-runtime`, and the backend-only `pooladapt-groq` Secret. No corpus/model
upload, embedding regeneration or benchmark rerun is needed.

```powershell
.\improvement\improvement_3\start_local.ps1 -Modal -Production
# Independent offline fixtures:
.\improvement\improvement_3\start_local.ps1 -FixtureDemo -Production
.\improvement\improvement_3\stop_local.ps1
```

URL: `http://127.0.0.1:3000/`. Installed dependencies and an existing production
build are required. Modal mode starts only Next.js, reusing ignored private
connection.json; no local Groq key is needed. Only the verified PoolAdapt endpoint
is accepted. After consolidated approval, the launching session may explicitly set
`POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED=1`; the private connection file also
retains the approved initialization preference. Select Dataset and Run Query;
one corpus is resident. GET navigation/refresh/filtering reads local snapshots,
never remote polling or retries. Readiness snapshots expire after 45 seconds;
Run Query checks and initializes the selected corpus in the same owner/request, including after scale-to-zero. There is no separate dataset initialization control. History filtering is labeled
as at most the latest 100 captured records. Preview text/quotes stay transient.

Generate Answer is opt-in for the four primary methods. The existing Groq client
uses `openai/gpt-oss-20b`, low reasoning, strict JSON, 1024 output tokens maximum,
and no retry/fallback. Send only the query and up to three CE-scored prefixes of
1200 characters. All cited documents need unique exact quotes; Python computes
Unicode offsets. Invalid replies never become valid answers. Experimental gate
`live-exact-coverage-v1` requires all original query tokens in these prefixes.
This lexical eligibility condition is not semantic entailment or calibrated
quality. Activation requires explicit approval; frozen F5/F6 gates remain unchanged.

Use existing `cloud.redeploy --live --receipt <private-path>` only after approval.
The new sanitized receipt binds exact source/resource hashes, workspace/main/app
ID, a fresh authorization ID, idle-target confirmation and current billing review.
It never reuses historical ledgers. Durable owned SQLite reservations enforce 12
queries, 600 physical CE pairs including admission, 6 Groq attempts, 4 lifecycle
actions, and a 30-minute dispatch window within at most one hour of approval.
Uncertain attempts consume allowance. Expiry/commit failure blocks new dispatch;
automated dispatch fails closed after receipt expiry. T4 remains max one/min
zero, concurrency one; recreate deployment prevents overlapping SQLite writers.
Rollback restores pre-F7.4 checkpoint code against the same main Volumes, preserving
resources. Approved compatibility redeployments retain the same validation counters; production is forbidden.

Timings are overlapping observations: query encoding is inside dense retrieval;
initialization is the corpus-owner load, not per-query time. Service allocation
estimates exclude image build, idle and transport; actual invoices remain unknown.
Live query timing is recorded independently of offline benchmark timing.


The corrected `2738721` deployment succeeded on 2026-12-25 in main, followed
by the approved owner-safeguard update. Both corpora and all four primary methods
ran with real BM25, stored dense vectors, RRF and Tesla T4 CUDA CE inference.
The browser checked Inspector, Trace, Dashboard and Monitoring without navigation
query dispatch. Three approved smoke questions abstained under the unchanged
experimental lexical gate; no Groq request was dispatched. At that checkpoint,
live provider output and citations were unverified; the F7.4B results below
supersede that status. The earlier image-build
failure was safely rolled back before this corrected deployment. No actual
invoice amount is asserted; retain the minimal consumed approval receipts.
The completed browser run used 12 queries, 360 physical CE attempts including
30 admission pairs, and 170 score-cache hits; all requests succeeded. Query
service latency was 0.399-17.902 seconds. No Groq attempt or token was used.
Measured query service allocation estimates about $0.0163 at the configured
tariff, excluding cold start, idle, image build and transport. The insufficient-
evidence control also abstained. The GPU subsequently scales to zero.

Start normal Studio with `./improvement/improvement_3/start_local.ps1 -Modal -Production -NoBrowser`;
stop its owned local processes with `./improvement/improvement_3/stop_local.ps1`.


Normal authenticated Playground operation is separate from automated validation.
The server marks automated POSTs with an owner-only
`POOLADAPT_AUTOMATED_VALIDATION=1` environment switch; browsers cannot set the
upstream marker. Keep this switch enabled only for the approved automated run,
then restart the local launcher without it. Automated reservations remain bound
to the same authorization ID across compatibility redeployments; no counters reset.

Owner-initiated queries use independent durable UTC-day safeguards. Configure
`POOLADAPT_USER_LIMITS_JSON` in the deployment environment before the existing
redeploy command; defaults are queries=100, ce_pairs=5000, generation=20,
initializations=10 and estimated_usd=0.80. Browser controls cannot raise these
limits. Atomic admission reserves up to 240 seconds for each cold owner (enforced startup timeout 180 seconds plus idle 60)
and 180 seconds per explicit request at the configured compute tariff, plus
bounded Groq token estimates. Rejected or duplicate admissions do not debit reservations; historical debits and uncertain attempts are never refunded or reset. Owner/container identity and initialization completion are recorded in the dispatch ledger. The dollar
safeguard can stop use before the count limits; it is an estimate, not a provider
invoice cap. It excludes independent image-build/storage charges. Per-query
pair/deadline limits, authentication, no background GPU polling and opt-in
Groq generation remain enforced. Normal usage does not expire with the short
automated-validation receipt; validation calls still expire and retain their caps.


F7.4B live-hybrid-evidence-v2 is experimental; v1 and 00a69e0 remain rollback points.
The previous manual smoke traces had finite CE logits/dense similarities, but
100% original-token coverage on three 1200-character prefixes blocked generation.
V2 requires actually CE-scored relevance: absolute Identity logit >=0 plus cosine
>=0.25 or content-token coverage >=0.25; it retains entities/numbers/negation and
requires explicit query numbers in an admitted prefix. These are engineering
floors, not thresholds calibrated on answer-sufficiency labels. Authored dev
fixtures are separate from live questions; no TEST/qrels, new models, corpus
encoding, pool normalization or frozen policy changes are involved.

Pre-generation UNKNOWN can permit a bounded answerability check, never a claim
of sufficient support. The existing Groq transport returns supported claims or
insufficient/conflicting abstention. In live mode, each claim selects a bounded
quote_id from the supplied CE-selected sources; the backend renders references
and runs the existing unique-literal-quote/context resolver for Unicode offsets.
Unknown choices/IDs, mismatched quotes and invalid output fail closed. Citation
structure is deterministic; semantic support is provider-reported and still
needs review. Small smoke tests do not establish scientific answer quality.
Only numeric signals/accounting persist; raw queries, answers and previews stay
transient. Playground citations open highlighted passages with CE/rank metadata
and Inspector links; no missing source titles/URLs are invented.

The new campaign completed 12 queries, 470 physical CE attempts including 80
admission pairs, and 10 Groq attempts. All four strategies ran; the final browser
run demonstrated cited answers for SciFact and FiQA and two SciFact negative
controls abstaining without generation. Eight earlier attempts were rejected
or failed before compatibility fixes; they remain consumed. One early provider
abstention hit the old metrics validator before usage persistence: its tokens
are N/A, not reconstructed. Known usage is 12625 input + 3198 output = 15823
reported tokens for nine provider attempts; known Groq estimate is $0.00329753.
Known service end-to-end latency spans 2.888-69.493s across eleven summaries.
Final successful answers took 7.105s/6.880s service and 2.147s/2.003s generation.

The original grant is <=16 queries/700 CE/10 Groq and 1800 planned active GPU
seconds. The executed narrower ledger caps are 12/480/10 with lifecycle actions
for compatibility restarts; the same authorization ID/counters survived every
redeploy. A one-hour dispatch/receipt window includes offline debugging and is
separate from GPU allocation. Owned dispatch intervals measured 366.4s; adding
cold/idle/metadata margins estimates 1284.3 allocation seconds (~$0.249 compute).
This is not an invoice; build/storage and one missing provider usage remain
unreconciled. The $0.80 reservation and last-reported $19.07 credit are planning
inputs, not freshly verified billing. Normal owner UTC-day safeguards remain
independent. Studio is left in normal Modal mode, without the automated marker.

Playground lifecycle incident (2026-12-25 UTC): v8 separated initialization from
query execution; the failed queries arrived 426 seconds after the last ready
completion, beyond the 60-second idle window. Daily reservations reached
$0.628432, so another old cold-owner reservation exceeded the $0.80 safeguard.
The UI concealed that deterministic 409 as an unknown outcome. The fix initializes
within the same gated query/owner, records owner/container identity, and preserves
all historical debits. Live Edge validation: SciFact Agentic cap50 used 40 CE pairs
(stability stop), FiQA cap50 used 50 (budget stop), plus 20 admission CE pairs.
Both returned 200; Inspector/Trace/Monitoring and corpus switching passed, zero
Groq calls and no navigation POSTs. Service times: 11.039/14.511 seconds; browser:
84.893/49.398 seconds. Daily reservation after both actions: $0.744809 of $0.80;
this is conservative planning, not an actual invoice. F7.5 was not started.

### F7.5 bounded performance and SAGE pilot (2026-12-27)

Continued from `68cd3e8` / deployed v9; rollback remains that checkpoint.
The deployed F7.5 source identity starts `ba324c94defe`. T4 FP32, batch8,
one owner/input and scale-to-zero remain unchanged. Reserve the current selected
CE invocation once before its batches; uncertain work stays consumed. Final
metadata writes share one durable commit. Same-owner initialization/switching,
authentication, normal UTC-day limits and frozen scoring/policies remain intact.

Equivalent diagnostic queries used 40/30 physical query CE pairs for SciFact/FiQA
(plus admission). Reranking fell 15.450→4.648s / 12.079→3.661s; service times
15.622→4.865s / 12.580→4.367s. These are single observations, not tail guarantees.
v9 synchronized CE predict wall time totaled only 0.698s for 90 pairs; durable reservations,
Volume commits and ten sequential proxy metadata reads explain major overhead.
The proxy now supports one metadata bundle, separate Server-Timing spans and a
hash-verified local research catalog without waking Modal. Browser navigation
passed all six pages; live browser comparison remains unavailable after a
transport failure, which was not automatically retried.

See `results/improvement_3/f75/profile.json` and `f75_timings.jsonl.gz` for compact
evidence, identities, schedules/amendment and reconciliation. Storage variability
made the original 260-trial schedule infeasible: 55 physical trials completed,
including warmups; calibration n=5/2 per K, held-out n=1 per dataset/K. P99 is
suppressed. Timings separate production scoring/reservation, predict wall time,
tokenization and CUDA-event forward time; transfer subspans remain unavailable.
Reservations explain 93.85% of measured stage time. Neither dataset meets the
minimum20/profile acceptance rule. SAGE remains **Insufficient Validation**:
there is no compatible fitted policy checkpoint, and new training was forbidden.
No SAGE quality result, substituted latency-only baseline or winner is invented.
The 250/500/1000ms scenarios (primary500, reserve25) remain experimental and
unaccepted. All 40 F6 aggregates / 86 statistical records stay unchanged.

Final accounting: 63 query/calibration trials +7 admissions, 2520 physical CE
pairs, zero LLM calls; historical ledgers and separate daily debits retained.
3360 conservative allocation-reservation seconds imply $0.651706 compute at the
rechecked public tariff, excluding independent build/storage/network charges;
this is not actual billed cost. GPU containers were observed at zero afterward.
Validation: 509 backend /44 frontend tests, 21 additional proxy/schema checks,
TypeScript, ESLint, production build and the isolated packaged-source check
(123 allowlisted files) passed.

### F7.5D: Neon operational accounting and history (2026-12-27)

The `mth1805/main/pooladapt-api` deployment now uses the existing pooled Neon
`neondb/pooladapt` database through `pooladapt-neon`. Runtime `pooladapt_app`
uses certificate-verified TLS/channel binding and has no schema CREATE privilege.
Owner-applied `monitoring/001_neon.sql` creates five versioned tables: schema
version, runtime recovery/authority, executions, allowance counters and dispatch
identities. No migrations run inside requests. SQLite remains supported for
FixtureDemo/offline work; deployed inference fails closed without Neon.

The read-only import verified all 42 legacy traces, 25 counters and 91 dispatch
identities, including exact content and accounting comparisons. SQLite and the
61 completed legacy JSONL dispatches remain unchanged on the runtime Volume.
Neon is the sole spending authority after cutover. **Do not roll back to v10's
SQLite ledger after new Neon admissions**: stop billable work and reconcile
Neon first. The v10 code/checkpoint `4116de6` is a reference, not an automatic
accounting rollback. No source corpus, embeddings or models moved to PostgreSQL.

Admission reserves the entire bounded request (including a lifecycle probe)
atomically. CE rounds spend that maximum in memory. Terminal persistence and
known-unused CE reconciliation share one transaction; ambiguous outcomes retain
their full reservation. Duplicate delivery reads a completed result or reports
unknown, never reruns inference. Groq accounting remains independently reserved.
There are two transactions per successful query and zero explicit Volume commits,
including initialization. Connections are reused; no transaction spans inference.

The same app's authenticated CPU-only `history` endpoint serves owner-scoped
history/inspection/traces/metrics, including pagination, without waking a GPU.
The trusted Next proxy uses `POOLADAPT_NEON_HISTORY=1` (also supported in the
existing private connection settings); it never exposes database credentials.
On lost POST delivery it may perform one CPU recovery read, without another POST.
This is still owner-only access, not a completed public multi-user auth system.
Metrics read the latest 10000 observations; retained data is paginated, payloads
are bounded to 8 MiB, and PostgreSQL never automatically deletes old history.
Retention/deletion remains explicit owner maintenance; monitor Free-plan capacity.

Bounded evidence is consolidated in `results/improvement_3/f75d.json`: nine unique
queries plus one duplicate delivery, 350 physical CE pairs including 20 admission
pairs, zero LLM calls. All four primary methods and both corpora ran. Seven warm
HTTP observations have median 3.272s, range 2.933–3.398s; the two physical Prefix50
reranks took 312/346ms. These are small diagnostic samples. Historical v10 and new
runtime observations are not a controlled latency experiment; FiQA's new cold
corpus initialization reused warm models. Two real-browser queries took
25.245/13.261s through rendering, including initialization. PostgreSQL round trips
still account for about 2.15–2.25s/request. New persisted executions average about
221KB JSONB each; full corpus/model data is excluded. Historical F7.5 evidence and
40 aggregates/86 statistical records are unchanged. Its profile is incompatible
with this new source/runtime; no SAGE recalibration or training was performed.
The F7.5D checkpoint-missing conclusion is superseded by F7.5E: the ignored
local Phase 2 checkpoint exists. Independent reconstruction of the original
647-query TRAIN recipe produces its exact SHA-256, without replacing the file.
The existing 13-feature median-imputer/100-tree RandomForest policy is reused.


CPU-only operator commands reuse `cloud.connect --neon audit|plan|test|rehearse|
import|verify|profile`; use the existing API dependency path when running `import`.
`plan` cannot open a PostgreSQL transaction; rehearsal and integration test writes
are rolled back. Import checks the exact deployed Neon-only source before cutover.

### F7.5E/F and F7.6 demonstration checkpoint

`results/improvement_3/f76.json` contains the compact final-runtime calibration,
matched diagnostics and sanitized validation evidence. The recovered SAGE model
is byte-identical to an independent 647-TRAIN reconstruction. Original pre-CE
features and cached quality were verified for SciFact VALIDATION 162 and FiQA
DEV 500, including exact reconstructed FiQA source-rank parity. Eight new SAGE
500ms/cap operating points extend the same F6 comparison cohorts in memory;
the original 40 aggregates and 86 statistical records remain unchanged. This is
calibrated cached simulation, without new full-cohort neural inference or new
statistical superiority claims. Physical calibration has 20 fit and five held-out
samples per K/dataset; five held-out policy outcomes cannot certify production SLOs.

Modal backend/history are pinned to `us-east` near Neon; public rates include its
1.75x placement multiplier. The rejected unpinned pilot remains charged and is
excluded from the final profile. Reservation SQL is pipelined and batched across
global/user/rate scopes, with two query transactions and no Volume commits.
New response payloads use bounded versioned compression; historical rows remain
readable and unchanged. Saved-result links perform authenticated CPU-only GETs.

Invitation-only HTTPS Basic authentication uses unique random passwords of at
least 32 characters in server-only `POOLADAPT_USERS_JSON`. Roles are `owner` and
`user`; authenticated user principals are derived on the Next server, never from
browser headers. Neon histories/inspection/traces are principal-scoped; monitoring
and administration are owner-only. Global daily, per-user daily and durable
three-per-minute admission limits apply. Local loopback keeps existing owner access;
remote private routes fail closed until authentication is configured. This is a
small academic invitation gate, not a verified public account/SSO deployment.

Normal local startup (from repository root):
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File improvement/improvement_3/start_local.ps1 -Modal -Production -NoBrowser
```
Stop with the matching `stop_local.ps1`. Never enable automated validation for
normal operation. Existing private connection settings retain initialization and
Neon history authorization. Secrets stay in Modal and server configuration.

Vercel preparation only; **no Vercel deployment was performed**. Root directory:
`improvement/improvement_3/ui`; preset Next.js; Node 24; install `npm ci`; build
`npm run build`; use the committed lockfile and Fluid compute. The Node query
route has `maxDuration=300`; set proxy timeout 180000 ms. A lost result is reconciled
by saved client ID through the CPU endpoint, never by automatically repeating POST.
Official constraints: https://vercel.com/docs/functions/configuring-functions/duration

Before any public release, the owner must configure one canonical HTTPS
`POOLADAPT_APP_ORIGIN`, invitation users/roles and these server-only environment
variables: `POOLADAPT_USERS_JSON`, `POOLADAPT_BACKEND_MODE=modal`,
`POOLADAPT_BACKEND_URL` (the existing protected Modal backend),
`POOLADAPT_MODAL_KEY`, `POOLADAPT_MODAL_SECRET`, `POOLADAPT_NEON_HISTORY=1`,
`POOLADAPT_CLOUD_INITIALIZATION_AUTHORIZED=1`, `POOLADAPT_PROXY_TIMEOUT_MS=180000`.
No Neon or Groq secret belongs in Vercel or a `NEXT_PUBLIC_` variable. The CPU
history URL remains the existing authenticated endpoint in this same app.
Verify invitations, cross-user denial, the canonical origin and cold-start/recovery
on the configured hosting project before sharing it. No schema migration is needed.
Live Groq tests include provider rate limits and semantic citation-review findings;
exact quote matches alone do not establish faithfulness. Keep public generation
restricted until those research limitations have been reviewed; never relax evidence
gates to improve answer counts. No plan upgrade or additional paid service is required.
