"""Command-line interface and optional HTTP Explorer server for semfs."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .fuse_mount import materialize_query_folder, mount_fuse
from .index import SemanticIndex

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"


def create_server(index: SemanticIndex, host: str = "127.0.0.1", port: int = 8099) -> ThreadingHTTPServer:
    class SemFSHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html = STATIC_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/query":
                qs = parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                matches = index.query(q, top_k=12)
                self._send_json(
                    {
                        "virtual_path": f"/mnt/smartfs/query/{q.strip().replace(' ', '-').lower()}",
                        "indexed_files": index.count(),
                        "entries": [
                            {
                                "symlink": m.symlink_name(i + 1),
                                "target": m.abs_path,
                                "rel_path": m.rel_path,
                                "score": round(m.score, 4),
                                "preview": m.preview,
                            }
                            for i, m in enumerate(matches)
                        ],
                    }
                )
                return

            self._send_json({"error": "Not found"}, status=404)

    return ThreadingHTTPServer((host, port), SemFSHandler)


def cmd_index(args: argparse.Namespace) -> int:
    idx = SemanticIndex(args.db, ollama_model=args.ollama_model)
    res = idx.index_directory(args.directory)
    print(f"Indexed {res['indexed']} new/changed file(s), {res['unchanged']} unchanged ({idx.count()} total) -> {args.db}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    idx = SemanticIndex(args.db, ollama_model=args.ollama_model)
    matches = idx.query(args.query, top_k=args.top_k)
    if args.json:
        print(
            json.dumps(
                [
                    {"symlink": m.symlink_name(i + 1), "target": m.abs_path, "score": round(m.score, 4)}
                    for i, m in enumerate(matches)
                ],
                indent=2,
            )
        )
        return 0
    slug = args.query.strip().replace(" ", "-").lower()
    print(f"/mnt/smartfs/query/{slug}/")
    for i, m in enumerate(matches, start=1):
        print(f"  lrwxrwxrwx  {m.symlink_name(i)} -> {m.abs_path}")
    return 0


def cmd_materialize(args: argparse.Namespace) -> int:
    idx = SemanticIndex(args.db, ollama_model=args.ollama_model)
    links = materialize_query_folder(idx, args.query, args.dest, top_k=args.top_k)
    print(f"Materialized {len(links)} semantic symlink(s) in {args.dest}")
    return 0


def cmd_mount(args: argparse.Namespace) -> int:
    idx = SemanticIndex(args.db, ollama_model=args.ollama_model)
    mount_fuse(idx, args.mountpoint, foreground=True)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        docs_dir = Path(tmp) / "docs"
        docs_dir.mkdir()
        topics = ["tax invoice 2026 receipt", "kubernetes ingress tls cert", "sqlite wal transaction lock", "python asyncio websocket"]
        for i in range(args.docs):
            (docs_dir / f"doc_{i:04d}.md").write_text(
                f"# Document {i}\nNotes about {topics[i % len(topics)]} and engineering runbook {i}.\n",
                encoding="utf-8",
            )
        idx = SemanticIndex(Path(tmp) / "bench.db")
        t0 = time.perf_counter()
        idx.index_directory(docs_dir)
        idx_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        hits = idx.query("tax-receipts-2026", top_k=10)
        q_ms = (time.perf_counter() - t1) * 1000
        print(f"Benchmark ({args.docs} docs): indexed in {idx_s * 1000:.1f}ms ({args.docs / max(idx_s, 1e-6):.0f} docs/sec), query in {q_ms:.2f}ms ({len(hits)} hits)")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    idx = SemanticIndex(args.db, ollama_model=args.ollama_model)
    if args.directory:
        idx.index_directory(args.directory)
    server = create_server(idx, host=args.host, port=args.port)
    print(f"semfs Explorer running at http://{args.host}:{args.port} ({idx.count()} indexed files)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semfs", description="Local-first semantic file system via FUSE and SQLite vector search.")
    parser.add_argument("--db", default="semfs.db", help="SQLite WAL index path (default: semfs.db)")
    parser.add_argument("--ollama-model", default="", help="Optional local Ollama embedding model (e.g. nomic-embed-text)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Index a local directory into SQLite vector store")
    p_idx.add_argument("directory")
    p_idx.set_defaults(func=cmd_index)

    p_q = sub.add_parser("query", help="List virtual symlinks for a semantic query")
    p_q.add_argument("query")
    p_q.add_argument("--top-k", type=int, default=10)
    p_q.add_argument("--json", action="store_true")
    p_q.set_defaults(func=cmd_query)

    p_mat = sub.add_parser("materialize", help="Materialize real OS symlinks for a query without /dev/fuse")
    p_mat.add_argument("query")
    p_mat.add_argument("dest")
    p_mat.add_argument("--top-k", type=int, default=10)
    p_mat.set_defaults(func=cmd_materialize)

    p_mnt = sub.add_parser("mount", help="Mount live FUSE virtual filesystem (requires fusepy + /dev/fuse)")
    p_mnt.add_argument("mountpoint")
    p_mnt.set_defaults(func=cmd_mount)

    p_bench = sub.add_parser("bench", help="Benchmark indexing & cosine query latency")
    p_bench.add_argument("--docs", type=int, default=200)
    p_bench.set_defaults(func=cmd_bench)

    p_srv = sub.add_parser("serve", help="Launch the interactive Semantic FS Web Explorer")
    p_srv.add_argument("directory", nargs="?", default="")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8099)
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
