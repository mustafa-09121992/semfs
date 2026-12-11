# semfs

**Local-First Semantic File System via FUSE & SQLite Vector Search** — turns any local folder into dynamic virtual directories populated with ranked symlinks by *meaning* (e.g., `/mnt/smartfs/query/tax-receipts-2026/`).

## Features
- **Dynamic Virtual Folders via FUSE** — Run `ls /mnt/smartfs/query/kubernetes-tls-ingress` and get real-time POSIX symlinks to the highest-similarity files on disk.
- **Zero-Dependency Local Embeddings + Optional Ollama** — Works 100% offline using L2-normalized token + character-trigram vectors, or switch to local neural embeddings with `--ollama-model nomic-embed-text`.
- **Incremental SQLite WAL Index** — Tracks `sha256` & `mtime` so only modified files are re-embedded.
- **Portable Symlink Materializer** — No `/dev/fuse`? `semfs materialize` creates real OS symlinks in any directory on Linux/macOS.
- **Interactive Virtual FUSE Web Explorer** — Browse semantic paths and symlink targets at `http://127.0.0.1:8099`.

## Quickstart
```bash
# 1. Index a local directory
python3 -m semfs index ~/Documents

# 2. Query semantic symlinks in the terminal
python3 -m semfs query "tax-receipts-2026"

# 3. Materialize real symlinks (no FUSE required)
python3 -m semfs materialize "tax-receipts-2026" ./virtual/tax-2026

# 4. Mount live FUSE filesystem (requires `pip install 'semfs[fuse]'`)
python3 -m semfs mount /mnt/smartfs

# 5. Or launch the interactive Web Explorer
python3 -m semfs serve ~/Documents --port 8099
```

## Benchmarks & Tests
```bash
python3 -m semfs bench --docs 200
python3 -m unittest discover -s tests -v
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the FUSE virtual inode layout and vector store design.

## License
MIT
