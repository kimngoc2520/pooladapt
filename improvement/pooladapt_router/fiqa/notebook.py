"""Generate a stdlib bootstrap notebook with hard-bound input identities."""
from __future__ import annotations
from pathlib import Path
from .common import atomic


def write_notebook(path: Path,manifest_sha: str,manifest: dict) -> None:
    """No owner slug, pip install, Git clone or unverified bootstrap execution."""
    cells=[]
    def md(value: str) -> None: cells.append(dict(cell_type='markdown',metadata={},source=value.splitlines(keepends=True)))
    def code(value: str) -> None: cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=value.splitlines(keepends=True)))
    md('# PoolAdapt FiQA F1 — toàn bộ 5.500 TRAIN query\nPrivate inputs, Internet OFF, free Tesla T4 GPU0. Run All / Save & Run All sau phê duyệt một lần. Không huấn luyện Router, không tái encode corpus. Notebook hiện chưa được chạy native Kaggle.\n')
    code('''from pathlib import Path
import hashlib, json, sys, zipfile, os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working/fiqa_router_f1')
EXPECTED_MANIFEST = '''+repr(manifest_sha)+'''
def one(name):
    paths = [p for p in INPUT.rglob(name) if p.is_file()]
    if len(paths) != 1: raise ValueError('Attach exactly one '+name+'; found '+str(len(paths)))
    return paths[0]
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()
mp = one('input_manifest.json')
assert digest(mp) == EXPECTED_MANIFEST, 'Wrong input manifest'
manifest = json.loads(mp.read_text())
receipt = json.loads(one('execution_receipt.json').read_text())
assert receipt.get('approved') is True and receipt.get('status') == 'OWNER_APPROVED_FREE_ONLY', 'Owner approval pending; see FINAL_UPLOAD_README.md'
assert receipt['input_manifest_sha256'] == EXPECTED_MANIFEST and receipt['contract'] == manifest['contract']
# Source bootstrap is checked against the hard-bound manifest before execution.
resource = one('fiqa_router_resources.bin')
assert digest(resource) == manifest['inputs'][resource.name]['sha256']
bootstrap = WORK/'bootstrap'
bootstrap.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(resource) as z:
    assert len(z.namelist()) == len(set(z.namelist())), 'Duplicate members'
    for name, expected in manifest['source_files'].items():
        assert '/' not in name and '\\\\' not in name and name.endswith('.py')
        data = z.read('code/f1/'+name)
        assert hashlib.sha256(data).hexdigest() == expected, 'Unverified runtime source'
        target = bootstrap/'f1'/name
        target.parent.mkdir(exist_ok=True)
        if target.exists(): assert digest(target) == expected, 'Existing bootstrap changed'
        else: target.write_bytes(data)
sys.path.insert(0, str(bootstrap))
from f1.transport import extract
from f1.common import validate_authorization
validate_authorization(receipt)
resource_root = WORK/'fiqa_router_resources'
extract(resource, resource_root, manifest['inputs'][resource.name]['sha256'], set(manifest['member_allowlists'][resource.name]))
sys.path.insert(0, str(resource_root/'deps'))
print('[01/10] Input hashes and isolated offline source verified')
''')
    md('## Chạy toàn cohort\nMỗi batch nội bộ 50 query; CE8 cặp/subbatch; cache dùng chung cho 10 action và Full100. Tự tiếp tục các stage đã commit. RAM, GPU, ETA và checkpoint hiện trong log. Giới hạn phiên cấu hình 11 giờ gồm 15 phút dự phòng export. Không xin duyệt từng batch.\n')
    code('''from f1.launch import launch
result = launch(INPUT, WORK, EXPECTED_MANIFEST, receipt['notebook_sha256'])
print(result)
''')
    md('## Tải và tiếp tục\nTrong Output, tải `fiqa_router_full_output.bin`, `.sha256.json`, `.manifest.json`. COMPLETE chỉ khi đủ 5.500 query và phân tích TRAIN hoàn tất. Mỗi 5 batch (250 query) có rolling `fiqa_router_checkpoint.bin` và `.sha256.json` trong `/kaggle/working/`. Tải cặp checkpoint thường xuyên; thư mục working không bảo đảm tồn tại sau mất phiên. Phiên mới: attach cùng private inputs và đúng một cặp checkpoint, chạy lại cùng notebook. Nếu dừng cưỡng bức giữa GPU và commit, marker inflight sẽ chặn để tránh tự tính lặp phần không xác định. Không xoá marker để ép chạy.\n')
    atomic(path,dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.13'),kaggle=dict(isInternetEnabled=False,isGpuEnabled=True)),cells=cells))
