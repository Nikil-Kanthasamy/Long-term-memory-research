"""Inventory local research artifacts without reading their contents.

This command is intentionally read-only: it reports file metadata and never
deletes, moves, hashes, or opens artifact contents.
"""
import argparse
import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ltm.secure_io import validate_distinct_output_paths, write_private_text


def classify_artifact(path, root):
    name = path.name.lower()
    relative = str(path.relative_to(root)).lower() if path != root else name
    combined = f"{name} {relative}"
    if "backup" in combined or name.endswith((".sqlite3.bak", ".db.bak")):
        return "database-backup"
    if "extraction" in combined or "checkpoint" in combined or "progress.json" in combined or "pending.json" in combined:
        return "benchmark-checkpoint"
    if "prediction" in combined or "hypoth" in combined:
        return "benchmark-predictions"
    if "prepared" in combined or "export" in combined or root.name.lower() == "data":
        return "benchmark-input-or-export"
    if "manifest" in combined or "paired-score" in combined:
        return "manifest-or-score-sidecar"
    if "content" in combined or "draft" in combined or "review" in combined:
        return "generated-content"
    if name.endswith((".sqlite", ".sqlite3", ".db")):
        return "live-or-checkpoint-database"
    if "result" in combined or "report" in combined or "score" in combined:
        return "evaluation-report"
    return "other"


def inventory_roots(roots):
    artifacts = []
    for supplied_root in roots:
        root = Path(supplied_root).expanduser().absolute()
        if not root.exists() and not root.is_symlink():
            raise FileNotFoundError(root)
        if root.is_symlink():
            candidates = [root]
            base = root.parent
        elif root.is_file():
            candidates = [root]
            base = root.parent
        else:
            base = root
            candidates = []
            for current, directories, files in os.walk(root, followlinks=False):
                current_path = Path(current)
                directories[:] = sorted(
                    name for name in directories
                    if not (current_path / name).is_symlink()
                )
                for name in sorted(directories):
                    candidate = current_path / name
                    if candidate.is_symlink():
                        candidates.append(candidate)
                candidates.extend(current_path / name for name in sorted(files))
        for path in candidates:
            metadata = path.lstat()
            is_link = stat.S_ISLNK(metadata.st_mode)
            artifacts.append({
                "root": str(root),
                "path": str(path),
                "relative_path": str(path.relative_to(base)),
                "category": classify_artifact(path, root),
                "size_bytes": metadata.st_size,
                "modified_at_utc": datetime.fromtimestamp(
                    metadata.st_mtime, timezone.utc
                ).isoformat(),
                "posix_mode": oct(stat.S_IMODE(metadata.st_mode)),
                "is_symlink": is_link,
            })
    artifacts.sort(key=lambda item: (item["root"], item["relative_path"]))
    totals = {}
    for item in artifacts:
        totals[item["category"]] = totals.get(item["category"], 0) + 1
    return {
        "schema_version": 1,
        "inventory_is_read_only": True,
        "file_count": len(artifacts),
        "counts_by_category": dict(sorted(totals.items())),
        "artifacts": artifacts,
        "limitations": (
            "This inventories only the supplied local paths. It does not discover "
            "provider-side copies, cloud snapshots, unmounted backups, deleted-file "
            "remnants, or copies outside the scanned roots. It does not read file contents."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True,
                        help="Local file or directory to inventory; may be repeated")
    parser.add_argument("--output", help="Optional JSON output path (owner-only on POSIX)")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="allow replacing an existing inventory report",
    )
    args = parser.parse_args()
    if args.output:
        try:
            validate_distinct_output_paths(
                {f"root_{index}": root for index, root in enumerate(args.root)},
                {"inventory": args.output},
                overwrite=args.overwrite,
            )
        except (FileExistsError, ValueError) as exc:
            parser.error(str(exc))
    report = inventory_roots(args.root)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        write_private_text(args.output, rendered, overwrite=args.overwrite)
        print(
            f"Saved private artifact inventory to {args.output} "
            f"({report['file_count']} file(s))."
        )
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
