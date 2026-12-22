"""Experimental MCP adapter (stdio, local only, no network listener).

Not part of the core package. Exposes memory_add / memory_search /
memory_pack over JSON-RPC 2.0 on stdin/stdout. Deletion is deliberately
NOT exposed: a tool-calling client should not be able to erase memory.
Namespace is required on every call and is partitioning, not auth —
whoever can launch this process can read its database file.

Usage: python examples/mcp_server.py [db_path]
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from agent_memory import AgentMemory

TOOLS = [
    {"name": "memory_add", "description": "Store a long-term memory",
     "inputSchema": {"type": "object", "required": ["content", "namespace"],
                     "properties": {
                         "content": {"type": "string"},
                         "namespace": {"type": "string"},
                         "kind": {"type": "string",
                                  "enum": ["episodic", "semantic", "procedural"]},
                         "importance": {"type": "number"}}}},
    {"name": "memory_search", "description": "Search memories with score breakdown",
     "inputSchema": {"type": "object", "required": ["query", "namespace"],
                     "properties": {"query": {"type": "string"},
                                    "namespace": {"type": "string"},
                                    "limit": {"type": "integer"}}}},
    {"name": "memory_pack", "description": "Pack memories into a token budget",
     "inputSchema": {"type": "object", "required": ["query", "namespace"],
                     "properties": {"query": {"type": "string"},
                                    "namespace": {"type": "string"},
                                    "token_budget": {"type": "integer"}}}},
]


def handle(mem: AgentMemory, req: dict) -> dict | None:
    method, rid = req.get("method"), req.get("id")
    params = req.get("params") or {}
    if method == "ping":
        result = {}
    elif method == "initialize":
        result = {"protocolVersion": "2024-11-05",
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "agent-memory-kit", "version": "0.1.0"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if not isinstance(args.get("namespace"), str) or not args["namespace"]:
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32602, "message": "namespace is required"}}
        if name in ("memory_add",) and not isinstance(args.get("content"), str):
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32602, "message": "content is required"}}
        if name in ("memory_search", "memory_pack") and not isinstance(args.get("query"), str):
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32602, "message": "query is required"}}
        if False:
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32602, "message": "namespace is required"}}
        if name == "memory_add":
            item = mem.add(args["content"], namespace=args["namespace"],
                           kind=args.get("kind", "episodic"),
                           importance=args.get("importance", 0.5), source="mcp")
            text = json.dumps(item.to_dict(), ensure_ascii=False)
        elif name == "memory_search":
            hits = mem.search(args["query"], namespace=args["namespace"],
                              limit=max(0, min(100, int(args.get("limit", 10)))))
            text = json.dumps([h.to_dict() for h in hits], ensure_ascii=False)
        elif name == "memory_pack":
            pack = mem.pack_context(args["query"], namespace=args["namespace"],
                                    token_budget=max(0, min(100000, int(args.get("token_budget", 1200)))))
            text = pack.text
        else:
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32601, "message": f"unknown tool {name}"}}
        result = {"content": [{"type": "text", "text": text}]}
    elif rid is None:
        return None  # notification
    else:
        return {"jsonrpc": "2.0", "id": rid,
                "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def main() -> int:
    db_path = sys.argv[1] if len(sys.argv) > 1 else "agent-memory.db"
    with AgentMemory(db_path) as mem:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                response = handle(mem, json.loads(line))
            except Exception as exc:  # never leak memory content in errors
                response = {"jsonrpc": "2.0", "id": None,
                            "error": {"code": -32603, "message": type(exc).__name__}}
            if response is not None:
                print(json.dumps(response, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
