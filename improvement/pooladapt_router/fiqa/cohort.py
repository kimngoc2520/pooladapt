"""TRAIN-only cohort extraction; excluded query bodies are never decoded."""
from __future__ import annotations
import json
import math
import re
from pathlib import Path
from typing import Any
from .common import require,csv_rows,identity


def train_qrels(path: Path,corpus_ids: set[str]) -> dict[str,dict[str,float]]:
    """Validate only the authorized physical TRAIN TSV."""
    require(path.name in {'train.tsv','train_qrels.tsv'},'TRAIN qrels path required')
    result={}; seen=set()
    for row in csv_rows(path,'\t'):
        q,d=row['query-id'],row['corpus-id']; value=float(row['score'])
        require(q and d in corpus_ids and math.isfinite(value) and value>=0,'Invalid TRAIN qrel')
        require((q,d) not in seen,'Duplicate TRAIN qrel'); seen.add((q,d))
        result.setdefault(q,{})[d]=value
    require(result and all(any(v>0 for v in rel.values()) for rel in result.values()),'TRAIN query without positive qrel')
    return result


def extract_queries(path: Path,ids: list[str]) -> list[dict[str,str]]:
    """Read JSON ID tokens first; decode text only for TRAIN IDs."""
    wanted=set(ids); found={}
    pattern=re.compile(rb'"_id"\s*:\s*("(?:[^"\\]|\\.)*")')
    with path.open('rb') as f:
        for line in f:
            require(len(line)<=2*1024**2,'Oversized query record')
            match=pattern.search(line); require(match is not None,'Query ID token missing')
            q=json.loads(match.group(1))
            if q not in wanted: continue
            row=json.loads(line); text=row['text']
            require(q not in found and isinstance(text,str) and bool(text.strip()),'Duplicate/empty TRAIN query')
            found[q]={'query_id':q,'query':text}
    require(set(found)==wanted and len(ids)==len(wanted),'Missing or duplicate TRAIN identities')
    return [found[q] for q in ids]


def nested_subsets(ids: list[str],sizes: list[int],seeds: list[int]) -> dict[str,Any]:
    """Nested query-ID-only subsets independent of judgments and outcomes."""
    import random
    result={}
    for seed in seeds:
        ordered=list(ids); random.Random(seed).shuffle(ordered)
        result[str(seed)]={str(n):dict(query_ids=ordered[:n],query_order_sha256=identity(ordered[:n])) for n in sizes if n<=len(ids)}
    return result
