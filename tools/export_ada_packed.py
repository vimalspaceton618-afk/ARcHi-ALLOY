#!/usr/bin/env python3
"""Export *verified* immutable ADA-Datasets v0.4 packed blocks to a Rust-readable
intermediate format. This remains a Python preprocessing bridge, not a new curator.

Only token IDs and target masks are written. The original release must remain
available and active throughout training. Operator must independently pin both
the release SHA and resulting export-manifest SHA. Not for massive datasets:
ALLOY's v0.2 CPU oracle is deliberately size-capped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from ada_datasets.training import TrainingRelease

SPLITS = ("train", "validation", "test")
SHA = re.compile(r"[0-9a-f]{64}\Z")


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(release_dir: Path, release_sha: str, status: Path, output: Path,
           batch_size: int = 64) -> dict:
    if not SHA.fullmatch(release_sha):
        raise ValueError("Independently pinned ADA release SHA-256 is required")
    if not status.is_file() or status.is_symlink():
        raise ValueError("Active ADA governance registry must be a regular file")
    if batch_size < 1 or batch_size > 2048:
        raise ValueError("Invalid row-group batch size")
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Export destination must not exist; exports are immutable")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".alloy-packed-", dir=output.parent))
    try:
        with TrainingRelease(release_dir, release_sha, status_path=status) as reader:
            # TrainingRelease enforces immutable tokenizer and active status.
            reader.check_active()
            metadata = {
                "format": "alloy-ada-packed-v1",
                "schema_version": 1,
                "release_manifest_sha256": reader.manifest_sha256,
                "tokenizer_sha256": reader.tokenizer_sha256,
                "vocab_size": reader.vocab_size,
                "sequence_length": reader.sequence_length,
                "special_tokens": reader.special_tokens,
                "splits": {},
            }
            for split in SPLITS:
                count = active = 0
                filename = f"{split}.jsonl"
                cursor = reader.cursor(split)
                with (stage / filename).open("w", encoding="utf-8", newline="\n") as out:
                    while True:
                        reader.check_active()
                        try:
                            rows, cursor = reader.next_batch(split, cursor, batch_size)
                        except StopIteration:
                            break
                        for row in rows:
                            # The official ADA loader has validated packing,
                            # loss mask, token IDs, hashes and split ownership.
                            data = {"input_ids": row["input_ids"],
                                    "loss_mask": row["loss_mask"]}
                            out.write(json.dumps(data, separators=(",", ":")) + "\n")
                            count += 1
                            active += sum(row["loss_mask"])
                expected = reader.manifest["splits"][split]
                if count != expected["block_count"] or active != expected["active_targets"]:
                    raise ValueError(f"Packed-release count drift for {split}")
                metadata["splits"][split] = {
                    "file": filename,
                    "sha256": digest_file(stage / filename),
                    "block_count": count,
                    "active_targets": active,
                }
            reader.check_active()
        manifest_path = stage / "manifest.json"
        manifest_path.write_text(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        export_sha = digest_file(manifest_path)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Destination appeared during curation export")
        os.rename(stage, output)
        return {
            "output": str(output),
            "release_sha256": release_sha,
            "export_manifest_sha256": export_sha,
            "block_counts": {
                split: metadata["splits"][split]["block_count"] for split in SPLITS
            },
        }
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", required=True, type=Path)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--status", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(export(args.release_dir, args.release_sha256, args.status,
                            args.output, args.batch_size), sort_keys=True))


if __name__ == "__main__":
    main()
