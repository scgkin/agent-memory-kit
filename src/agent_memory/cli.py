"""Minimal CLI: agent-memory add|search|pack|forget|restore|recent|prune|stats|duplicates|export|import."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import AgentMemory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-memory")
    parser.add_argument("--db", default="agent-memory.db", help="SQLite file")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--version", action="version",
                        version=f"agent-memory-kit {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add")
    p.add_argument("content")
    p.add_argument("--kind", default="episodic",
                   choices=["episodic", "semantic", "procedural"])
    p.add_argument("--tags", default="")
    p.add_argument("--importance", type=float, default=0.5)
    p.add_argument("--source", default="")
    p.add_argument("--pinned", action="store_true")

    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=10)

    p = sub.add_parser("pack")
    p.add_argument("query")
    p.add_argument("--budget", type=int, default=1200)

    p = sub.add_parser("forget")
    p.add_argument("memory_id")

    p = sub.add_parser("explain")
    p.add_argument("memory_id")

    p = sub.add_parser("restore")
    p.add_argument("memory_id")

    p = sub.add_parser("recent")
    p.add_argument("--limit", type=int, default=10)

    sub.add_parser("prune")
    sub.add_parser("stats")
    sub.add_parser("duplicates")
    sub.add_parser("export")

    p = sub.add_parser("import")
    p.add_argument("file", nargs="?", default="-",
                   help="JSON file to import, or - for stdin")

    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run(args) -> int:
    with AgentMemory(args.db) as mem:
        if args.cmd == "add":
            item = mem.add(args.content, kind=args.kind,
                           namespace=args.namespace,
                           tags=[t for t in args.tags.split(",") if t],
                           importance=args.importance, source=args.source,
                           pinned=args.pinned)
            print(json.dumps(item.to_dict(), ensure_ascii=False))
        elif args.cmd == "search":
            for item in mem.search(args.query, namespace=args.namespace,
                                   limit=args.limit):
                print(f"{item.score:.3f} {item.score_parts} "
                      f"[mem:{item.id}] {item.content}")
        elif args.cmd == "pack":
            pack = mem.pack_context(args.query, token_budget=args.budget,
                                    namespace=args.namespace)
            print(pack.text)
            print(f"\n# tokens {pack.tokens_used}/{pack.token_budget}, "
                  f"dropped {len(pack.dropped)}", file=sys.stderr)
        elif args.cmd == "forget":
            print("forgotten" if mem.forget(args.memory_id) else "not found")
        elif args.cmd == "stats":
            print(json.dumps(mem.stats(namespace=args.namespace), indent=2))
        elif args.cmd == "duplicates":
            for a, b, sim in mem.duplicates(namespace=args.namespace):
                print(f"{sim:.2f} [mem:{a.id}] {a.content!r} ~ "
                      f"[mem:{b.id}] {b.content!r}")
        elif args.cmd == "explain":
            info = mem.explain(args.memory_id)
            print(json.dumps(info, ensure_ascii=False, indent=2)
                  if info else "not found")
        elif args.cmd == "restore":
            print("restored" if mem.restore(args.memory_id) else "not superseded")
        elif args.cmd == "recent":
            for item in mem.recent(namespace=args.namespace, limit=args.limit):
                print(f"[mem:{item.id}] ({item.kind}) {item.content}")
        elif args.cmd == "prune":
            print(f"pruned {mem.prune_expired()}")
        elif args.cmd == "export":
            print(mem.export_json(namespace=args.namespace))
        elif args.cmd == "import":
            payload = (sys.stdin.read() if args.file == "-"
                       else open(args.file, encoding="utf-8").read())
            print(f"imported {mem.import_json(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
