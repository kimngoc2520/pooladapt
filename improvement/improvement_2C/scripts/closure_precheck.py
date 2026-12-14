from closure_support import *
from closure_package import CLAIMS
import re
for c in CLAIMS:
 for s in c['artifact_path'].split('; '):
  if not (ROOT/s).exists():print('CLAIM_MISSING',c['claim_id'],s)
for p in F.glob('*.md'):
 for u in re.findall(r'(?<!!)\[[^\]]*\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
  if u.startswith(('http','#')):continue
  target=u.split('#')[0].strip('<>')
  if target and not (p.parent/target).exists():print('LINK_MISSING',p.name,target)
print('BKEYS',list(B))
