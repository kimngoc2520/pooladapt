"""Synthetic tests for portable cache reuse and refusal of incompatible data."""
from __future__ import annotations

import copy
import argparse
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import fiqa_kaggle as transfer
import prepare_fiqa as prep
from run_cross_domain import digest


class TransferTests(unittest.TestCase):
    """Validate cache boundaries with invented corpus IDs and unit vectors."""
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.corpus = {"SYNTH-A": {"text": "a"}, "SYNTH-B": {"text": "b"}}
        self.info = {"sha256": transfer.EXPECTED_CORPUS}
        self.model = {"model_id": "synthetic", "local_snapshot": "C:/old/revision",
                      "local_snapshot_directory_revision": "revision", "files": {"tokenizer.json": "hash"}}
        self.config = {"cache_root": "cache", "dense": {"batch_size": 8, "checkpoint_rows": 256,
                       "model_id": "synthetic", "local_snapshot": "C:/old/revision"}}
        self.cache = self.root / "source"
        self.cache.mkdir()
        rows = np.zeros((2, 384), np.float32)
        rows[:, 0] = 1
        np.save(self.cache / "embeddings.npy", rows)
        (self.cache / "document_ids.json").write_text(json.dumps(list(self.corpus)))
        self.metadata = {"contract": prep.encoding_contract(self.info, self.model, list(self.corpus), 256),
                         "shape": [2, 384], "status": "COMPLETE", "completed_rows": 2,
                         "embedding_sha256": digest(self.cache / "embeddings.npy"),
                         "document_ids_sha256": digest(self.cache / "document_ids.json")}
        self.publish()

    def publish(self) -> None:
        prep.atomic_json(self.cache / "metadata.json", self.metadata)

    def test_portability_and_exact_semantic_rejection(self) -> None:
        moved = {**self.model, "local_snapshot": "/kaggle/input/revision"}
        other = copy.deepcopy(self.config)
        other["dense"].update(local_snapshot="/kaggle/input/revision", batch_size=64)
        self.assertEqual(prep.cache_location(self.config, self.info, self.model), prep.cache_location(other, self.info, moved))
        prep.verify_dense_cache(self.cache, self.info, moved, list(self.corpus), 256)
        for change in ({"files": {"tokenizer.json": "different"}}, {"local_snapshot_directory_revision": "wrong"}):
            with self.assertRaises(ValueError):
                prep.inspect_checkpoint(self.cache, self.info, {**moved, **change}, list(self.corpus))
        with self.assertRaises(ValueError):
            prep.inspect_checkpoint(self.cache, self.info, moved, list(self.corpus), 128)
        with self.assertRaises(ValueError):
            prep.inspect_checkpoint(self.cache, self.info, moved, list(self.corpus)[::-1])

    def test_partial_tail_ignored_and_committed_corruption_rejected(self) -> None:
        rows = np.load(self.cache / "embeddings.npy", mmap_mode="r+")
        rows[1] = np.nan
        rows.flush()
        del rows
        self.metadata.update(status="INCOMPLETE", completed_rows=1)
        self.publish()
        prep.inspect_checkpoint(self.cache, self.info, self.model, list(self.corpus))
        with self.assertRaises(ValueError):
            prep.verify_dense_cache(self.cache, self.info, self.model, list(self.corpus), 256)
        self.metadata["completed_rows"] = 2
        self.publish()
        with self.assertRaises(ValueError):
            prep.inspect_checkpoint(self.cache, self.info, self.model, list(self.corpus))

    def test_complete_cache_reuse_never_encodes(self) -> None:
        class Model:
            max_seq_length = 256
            get_sentence_embedding_dimension = staticmethod(lambda: 384)
            def encode(self, *args: object, **kwargs: object) -> None:
                raise AssertionError("Complete cache must not encode")
        with patch.object(prep, "cache_location", return_value=self.cache), patch.object(prep, "ROOT", self.root):
            _, metadata = prep.prepare_embeddings(self.corpus, self.info, Model(), self.model, self.config, "cpu", False)
        self.assertEqual(metadata["reuse"], "VERIFIED_COMPLETE_CACHE")

    def test_transfer_copy_preserves_source_and_refuses_overwrite(self) -> None:
        original = digest(self.cache / "metadata.json")
        with patch.object(prep, "ROOT", self.root), patch.object(transfer, "load_corpus_only", return_value=(self.corpus, self.info)), \
             patch.object(transfer, "local_model_identity", return_value=self.model):
            target = transfer.stage_cache(self.cache, self.config, complete=True)
            self.assertEqual(digest(target / "embeddings.npy"), self.metadata["embedding_sha256"])
            self.assertEqual(digest(self.cache / "metadata.json"), original)
            with self.assertRaises(FileExistsError):
                transfer.stage_cache(self.cache, self.config, complete=True)

    def test_archive_traversal_rejected(self) -> None:
        archive = self.root / "invalid.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("../outside", "invalid")
        with self.assertRaises(ValueError):
            transfer.extract_zip(archive, self.root / "extract")

    def test_export_import_roundtrip_without_inference(self) -> None:
        archive = self.root / "complete.zip"
        with patch.object(prep, "ROOT", self.root), patch.object(transfer, "ROOT", self.root), \
             patch.object(transfer, "read_config", return_value=self.config), \
             patch.object(transfer, "load_corpus_only", return_value=(self.corpus, self.info)), \
             patch.object(transfer, "local_model_identity", return_value=self.model):
            transfer.export_cache(argparse.Namespace(config=Path("synthetic"), cache=self.cache,
                allow_partial=False, report_dir=None, output=archive))
            transfer.import_cache(argparse.Namespace(config=Path("synthetic"), archive=archive))
            target = prep.cache_location(self.config, self.info, self.model)
            self.assertEqual(digest(target / "embeddings.npy"), self.metadata["embedding_sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
