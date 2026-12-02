"""Count reusable image decodes in manifest-order development evaluation batches."""

import argparse
import csv
import json
from pathlib import Path


def audit_development_batches(manifest: Path, batch_size: int) -> dict[str, int]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    rows = batches = reuse = batches_with_reuse = 0
    seen: set[str] = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "image_path" not in (reader.fieldnames or []):
            raise ValueError("Development manifest must contain an image_path column")
        for row in reader:
            if rows % batch_size == 0:
                batches += 1
                seen.clear()
                repeated = False
            path = row["image_path"]
            if not path:
                raise ValueError(f"Missing image path in manifest row {reader.line_num}")
            if path in seen:
                reuse += 1
                if not repeated:
                    batches_with_reuse += 1
                    repeated = True
            seen.add(path)
            rows += 1
    return {
        "batch_size": batch_size,
        "annotation_rows": rows,
        "batches": batches,
        "batches_with_reuse": batches_with_reuse,
        "avoidable_decodes": reuse,
        "decodes_with_batch_reuse": rows - reuse,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_manifest", type=Path)
    parser.add_argument("--batch-size", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_development_batches(args.dev_manifest, args.batch_size), indent=2))
