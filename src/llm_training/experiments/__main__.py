"""Backfill, inspect, and export the durable experiment registry."""

import argparse
import json
from pathlib import Path

from .registry import DEFAULT_DB, Registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    commands = parser.add_subparsers(dest="command", required=True)
    sync = commands.add_parser("sync", help="Summarize existing run folders without loading weights")
    sync.add_argument("roots", nargs="*", type=Path, default=[Path("artifacts")])
    commands.add_parser("list", help="Show size, loss, token budget, and wall throughput")
    query = commands.add_parser("query", help="Read-only SQL over runs and milestones")
    query.add_argument("sql")
    export = commands.add_parser("export", help="Save portable summaries outside artifacts")
    export.add_argument("path", nargs="?", type=Path, default=DEFAULT_DB.with_suffix(".json"))
    restore = commands.add_parser("restore", help="Restore the database from an exported summary")
    restore.add_argument("path", type=Path)
    args = parser.parse_args()
    registry = Registry(args.db)
    try:
        if args.command == "sync":
            directories = set()
            for root in args.roots:
                if (root / "metadata.json").exists() or (root / "checkpoint.json").exists():
                    directories.add(root.resolve())
                directories.update(p.parent.resolve() for p in root.rglob("metadata.json"))
                directories.update(p.parent.resolve() for p in root.rglob("checkpoint.json")
                                   if not any((ancestor / "metadata.json").exists()
                                              for ancestor in p.parent.parents))
            count, errors = 0, []
            for directory in sorted(directories):
                try:
                    metadata_path = directory / "metadata.json"
                    if metadata_path.exists() and not json.loads(metadata_path.read_text()).get("model_config"):
                        continue
                    registry.sync_run(directory)
                    count += 1
                except (ValueError, KeyError, OSError) as error:
                    errors.append({"path": str(directory), "error": str(error)})
            registry.export(args.db.with_suffix(".json"))
            print(json.dumps({"synced_runs": count, "errors": errors,
                              "database": str(args.db), "snapshot": str(args.db.with_suffix('.json'))}, indent=2))
        elif args.command == "export":
            registry.export(args.path)
            print(args.path)
        elif args.command == "restore":
            registry.restore(args.path)
            print(f"Restored {args.path}")
        else:
            registry.refresh_presence()
            sql = ("SELECT name,description,parameter_count,total_tokens,final_val_loss,"
                   "round(wall_tokens_per_second) AS wall_tok_s,artifacts_present FROM runs "
                   "ORDER BY parameter_count,name" if args.command == "list" else args.sql)
            if not sql.lstrip().lower().startswith(("select", "with")):
                parser.error("query accepts SELECT statements")
            rows = [dict(row) for row in registry.connection.execute(sql)]
            print(json.dumps(rows, indent=2, ensure_ascii=False))
    finally:
        registry.close()


if __name__ == "__main__":
    main()
