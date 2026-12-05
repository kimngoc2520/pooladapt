"""Populate P3 operating-point predictions from the manifested Full OOF output.

This recovery utility is intentionally narrow: it accepts only the authenticated
pre-operation table hash, removes the known duplicated trailing CSV projection,
and performs an order-preserving, one-to-one join on ``query_id``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
TABLE = ROOT / "results" / "baseline_verification" / "query_level_table.csv"
RUN = ROOT / "results" / "runs" / "a1_development_20261204T075823Z"
OOF = RUN / "feature_ablation" / "oof_predictions.csv"
ROLLBACK_SHA256 = "35ac5fc70210a293b3d859fe46dbce6d69ad745ae3129326918820ee8d9cc41f"
K_DOMAIN = {"10", "20", "30", "50", "100"}


def sha256(path: Path) -> str:
    """Return a SHA-256 digest without changing *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1_048_576), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    """Authenticate sources and atomically materialize the two OP columns."""
    if sha256(TABLE) != ROLLBACK_SHA256:
        raise ValueError("refusing to overwrite a table that is not the authenticated rollback copy")
    manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    if sha256(OOF) != manifest["output_hashes"]["feature_ablation/oof_predictions.csv"]:
        raise ValueError("OOF source hash does not match its run manifest")

    with TABLE.open(encoding="utf-8-sig", newline="") as stream:
        physical_rows = list(csv.reader(stream))
    header, values = physical_rows[0], physical_rows[1:]
    canonical_header = header[:34]
    duplicate_tail = header[34:]
    if len(header) != 44 or duplicate_tail != canonical_header[24:] or len(values) != 809:
        raise ValueError("rollback table does not have the recorded duplicated trailing projection")
    if any(len(row) != 44 or row[34:] != row[24:34] for row in values):
        raise ValueError("rollback data does not have a byte-equivalent duplicated trailing projection")
    if canonical_header[0] != "query_id" or canonical_header[22:24] != ["K_pred_op1", "K_pred_op2"]:
        raise ValueError("rollback table has an unexpected canonical schema")
    rows = [dict(zip(canonical_header, row[:34], strict=True)) for row in values]
    ids = [row["query_id"] for row in rows]
    if len(set(ids)) != len(ids) == 809:
        raise ValueError("rollback query IDs are not unique")

    with OOF.open(encoding="utf-8-sig", newline="") as stream:
        oof_rows = list(csv.DictReader(stream))
    sources: dict[str, dict[str, str]] = {}
    for output_name, target in (("K_pred_op1", "11"), ("K_pred_op2", "20")):
        selected = [row for row in oof_rows if row["configuration"] == "full" and row["target_average_K"] == target]
        index = {row["query_id"]: row["policy_K"] for row in selected}
        if not (len(selected) == len(index) == 809) or set(index) != set(ids):
            raise ValueError(f"Full target-{target} source is not a one-to-one 809-query join")
        if set(index.values()) - K_DOMAIN:
            raise ValueError(f"Full target-{target} has a policy K outside the approved domain")
        sources[output_name] = index
    for row in rows:
        row["K_pred_op1"] = sources["K_pred_op1"][row["query_id"]]
        row["K_pred_op2"] = sources["K_pred_op2"][row["query_id"]]
    totals = {name: sum(int(row[name]) for row in rows) for name in sources}
    expected_totals = {"K_pred_op1": 8890, "K_pred_op2": 16170}
    if totals != expected_totals:
        raise ValueError(f"unexpected operating-point totals: {totals}")
    means = {"K_pred_op1": "10.9888751545117", "K_pred_op2": "19.9876390605686"}

    temporary = TABLE.with_suffix(".csv.p3_join_tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=canonical_header, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, TABLE)
    print(json.dumps({"rows": len(rows), "source_sha256": sha256(OOF), "table_sha256": sha256(TABLE), "means": means}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
