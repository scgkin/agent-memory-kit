"""End-to-end demo: remember, correct, pack context. Run: python examples/demo.py"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from agent_memory import AgentMemory

mem = AgentMemory()  # in-memory; pass a path for persistence
mem.add("User prefers dark mode and large fonts", kind="semantic",
        tags=["preference"], importance=0.9, source="chat")
old = mem.add("User uses Vim as the main editor", kind="semantic", importance=0.7)
mem.add("Deploy alpha with docker compose, then run smoke tests",
        kind="procedural", importance=0.85, source="runbook")
mem.add("用户偏好深色模式，字体要大", kind="semantic", importance=0.9)

# Explicit correction: history is kept, default search sees the new fact.
mem.supersede(old.id, "User switched to VS Code as the main editor")

print("== search: editor ==")
for hit in mem.search("main editor"):
    print(f"{hit.score:.3f} {hit.score_parts} {hit.content}")

print("\n== pack_context: editor preference (budget 200) ==")
pack = mem.pack_context("editor preference dark mode", token_budget=200)
print(pack.text)
print(f"# tokens {pack.tokens_used}/{pack.token_budget}")

print("\n== stats ==")
print(mem.stats())
