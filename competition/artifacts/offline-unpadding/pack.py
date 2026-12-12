"""Emit verified small benchmark artifacts before the GPU job exits."""

import base64
import hashlib
import json
import sys
import tarfile
from pathlib import Path

archive = Path("/tmp/unpadding-training-artifacts.tar.gz")
excluded = {"datasets-cache", "hf", "tmp", "checkpoints", "__pycache__"}
with tarfile.open(archive, "w:gz") as tar:
    for directory in ("unpadding-output", "unpadding-results", "unpadding-diagnostics"):
        root = Path("/tmp") / directory
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if excluded.intersection(path.relative_to(root).parts):
                continue
            if path.is_file() and path.suffix in (
                ".json",
                ".jsonl",
                ".yaml",
                ".yml",
                ".txt",
                ".log",
                ".xml",
            ):
                tar.add(path, arcname=str(path.relative_to("/tmp")))
payload = archive.read_bytes()
encoded = base64.b64encode(payload).decode()
chunks = [encoded[i : i + 4096] for i in range(0, len(encoded), 4096)]
sys.stdout.write(
    "RETENTION_ARTIFACT_META "
    + json.dumps(
        {
            "exit_code": int(sys.argv[1]),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "chunks": len(chunks),
        }
    )
    + "\n"
)
sys.stdout.flush()
for index, chunk in enumerate(chunks):
    sys.stdout.write(f"RETENTION_ARTIFACT_B64 {index}/{len(chunks)} {chunk}\n")
    sys.stdout.flush()
