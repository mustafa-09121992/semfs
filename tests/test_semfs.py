"""Deterministic integration tests for semfs vector index, VirtualSemFS FUSE layer, and symlink materializer."""

from __future__ import annotations

import stat
import tempfile
import unittest
from pathlib import Path

from semfs import cli
from semfs.fuse_mount import VirtualSemFS, materialize_query_folder
from semfs.index import SemanticIndex


class TestSemFS(unittest.TestCase):
    def test_index_query_virtual_fuse_and_materialize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "docs"
            root.mkdir()
            tax_file = root / "q1-tax-receipt-2026.md"
            tax_file.write_text("# 2026 Q1 Tax Receipt\nDeductible business expenses and invoices.\n", encoding="utf-8")
            k8s_file = root / "k8s-ingress.md"
            k8s_file.write_text("# Kubernetes Ingress TLS\nCert-manager Let's Encrypt renewal guide.\n", encoding="utf-8")

            idx = SemanticIndex(Path(tmp) / "semfs.db")
            stats1 = idx.index_directory(root)
            self.assertEqual(stats1["indexed"], 2)
            # Second run should detect unchanged sha256
            stats2 = idx.index_directory(root)
            self.assertEqual(stats2["unchanged"], 2)

            vfs = VirtualSemFS(idx)
            self.assertIn("query", vfs.readdir("/"))
            entries = vfs.readdir("/query/tax-receipts-2026")
            symlinks = [e for e in entries if e not in (".", "..")]
            self.assertTrue(len(symlinks) >= 1)
            self.assertIn("q1-tax-receipt-2026.md", symlinks[0])

            st = vfs.getattr(f"/query/tax-receipts-2026/{symlinks[0]}")
            self.assertTrue(stat.S_ISLNK(st["st_mode"]))
            self.assertEqual(vfs.readlink(f"/query/tax-receipts-2026/{symlinks[0]}"), str(tax_file.resolve()))

            # Materialize real OS symlinks
            mat_dir = Path(tmp) / "mat"
            created = materialize_query_folder(idx, "tax-receipts-2026", mat_dir)
            self.assertGreaterEqual(len(created), 1)
            self.assertTrue(created[0].is_symlink())
            self.assertEqual(created[0].resolve(), tax_file.resolve())

    def test_cli_bench(self):
        self.assertEqual(cli.main(["bench", "--docs", "40"]), 0)


if __name__ == "__main__":
    unittest.main()
