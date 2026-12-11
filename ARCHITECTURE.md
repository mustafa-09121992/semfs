# Architecture — `semfs`

## Concept
Traditional filesystems force a single static hierarchy. `semfs` projects a **meaning-indexed virtual filesystem** over any local directory:

```text
/mnt/smartfs/
├── README.txt
└── query/
    ├── tax-receipts-2026/
    │   ├── 01_92pct_q1-tax-invoice.md   -> /home/user/docs/finance/q1-tax-invoice.md
    │   └── 02_81pct_2026-deductions.txt -> /home/user/docs/taxes/2026-deductions.txt
    └── kubernetes-ingress-tls/
        └── 01_88pct_ingress-runbook.md  -> /home/user/notes/infra/ingress-runbook.md
```

## Components
1. **Local Embedding Engine (`semfs/embeddings.py`)**
   - Default zero-dependency **L2-normalized hashed subword + token vector** (256 dimensions) so `semfs` runs completely offline with zero GPU or Python C-extensions.
   - Optional **Ollama embedding adapter** (`--ollama-model nomic-embed-text`) for dense neural embeddings via local `http://127.0.0.1:11434/api/embeddings`.
2. **SQLite WAL Vector Store (`semfs/index.py`)**
   - Stores file metadata (`abs_path`, `mtime`, `sha256`, `preview`) and normalized float vectors in SQLite (`PRAGMA journal_mode=WAL`) for incremental re-indexing.
3. **FUSE Virtual Filesystem & Symlink Materializer (`semfs/fuse_mount.py`)**
   - Implements POSIX `getattr`, `readdir`, and `readlink` so `ls /mnt/smartfs/query/my-topic` dynamically queries the vector store and synthesizes ranked symlinks to the real underlying files.
   - Includes `semfs materialize` for environments without `/dev/fuse` (e.g., restricted containers or CI), projecting real OS symlinks into a target folder.
