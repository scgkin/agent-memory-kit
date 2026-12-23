# Agent Memory Kit 🧠

> Auditable, local-first long-term memory and context packing for AI agents.
> Zero dependencies. One SQLite file. Every retrieval decision explainable.


🌐 [English](README.md) · [简体中文](README.zh-CN.md) · [Русский](README.ru.md) · [한국어](README.ko.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-0-00C2A8?style=flat-square)
![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-red?style=flat-square)
![Tests](https://img.shields.io/badge/tests-56%20passing-brightgreen?style=flat-square)
![CI](https://github.com/scgkin/agent-memory-kit/actions/workflows/ci.yml/badge.svg)

## Why this exists

Mature memory systems (mem0, Letta, Graphiti, LangMem) are powerful —
and heavy: LLM extraction, embedding models, vector/graph databases,
hosted platforms. Sometimes you want the opposite:

- a memory layer you can **read end-to-end in one sitting**,
- that runs **offline on any machine** with no API key,
- where you can answer *"why was this memory recalled?"* with numbers,
- and where corrections **never silently overwrite history**.

That is this kit. It is a deterministic lexical baseline, **not** a
semantic search engine — paraphrases without shared words will miss,
and the docs say so plainly. See [docs/DESIGN.md](docs/DESIGN.md) for
what was borrowed from mature systems and what was deliberately cut.

## Features

- 🤖 **Three memory kinds** — `episodic` (events), `semantic` (facts),
  `procedural` (how-to), with tags, importance, source provenance, TTL
- 🔍 **Explainable hybrid retrieval** — relevance + importance + recency
  decay, every hit returns its `score_parts` breakdown
- ✏️ **Explicit correction** — `supersede()` marks old facts invalid
  instead of overwriting; history stays queryable, `restore()` cascades
  downstream so a chain always has exactly one active head
- 📦 **Context packing** — fit memories into a token budget by
  score-per-token, with the dropped list reported, wrapped as
  *untrusted data* against stored prompt injection
- 🗂️ **Namespace isolation** — per user / project / agent partitioning
- 🇨🇳 **Chinese lexical search** — CJK unigram+bigram indexing, no
  external segmenter
- 🧹 **Honest forgetting** — `forget()` physically deletes rows and
  index entries; `duplicates()` reports near-duplicates but never
  auto-merges
- 🔁 **Multi-stage fallback search** — direct hits first, then associative expansion from weak hits (fully zero-hit queries return [] — no seeding, no gate relaxation), each hit labelled `fallback_level`, associative hits carry seed/tag `provenance` paths; semantic similarity gate prevents forced matches
- 🔌 **CLI + experimental MCP adapter** — stdio-only, namespace
  required, deletion deliberately not exposed to tool callers

## Quickstart

```bash
git clone https://github.com/scgkin/agent-memory-kit
cd agent-memory-kit
python examples/demo.py
python -m unittest discover -s tests
```

```python
import sys; sys.path.insert(0, "src")
from agent_memory import AgentMemory

mem = AgentMemory("agent-memory.db")
mem.add("User prefers dark mode and large fonts",
        kind="semantic", tags=["preference"], importance=0.9, source="chat")
old = mem.add("User uses Vim as the main editor", kind="semantic")
mem.supersede(old.id, "User switched to VS Code as the main editor")

for hit in mem.search("main editor"):
    print(hit.score, hit.score_parts, hit.content)

pack = mem.pack_context("editor preference", token_budget=800)
print(pack.text)          # prompt-ready, memories marked untrusted
print(pack.tokens_used, len(pack.dropped))
```

## API at a glance

| Method | What it does |
|---|---|
| `add(content, kind=, namespace=, tags=, importance=, ttl_days=, source=)` | store a memory (exact duplicates return the existing item) |
| `search(query, namespace=, kind=, limit=)` | explainable lexical retrieval with `score_parts` |
| `pack_context(query, token_budget=, namespace=)` | budget-fitted, untrusted-data-framed context block |
| `supersede(old_id, new_content)` / `restore(id)` | explicit correction with history, and its undo |
| `forget(id)` / `prune_expired()` | physical deletion / TTL cleanup |
| `recent()` / `duplicates()` / `stats()` | browse, near-duplicate report (never auto-merge), counts |
| `export_json()` / `import_json(payload)` | validated, capped, atomic JSON round-trip |
| `explain(id)` / `forget_preview(id)` | static provenance + supersede chain / deletion impact |
| `add(..., pinned=True)` | explicit pack priority, capped at 40% of the budget |

One `AgentMemory` instance is safe to share across threads; file
databases use WAL mode. Input is validated strictly and imports are
checked in full before anything is written.

## CLI

```bash
PYTHONPATH=src python -m agent_memory.cli --db mem.db add "alpha deploy uses docker" --kind procedural
PYTHONPATH=src python -m agent_memory.cli --db mem.db search "alpha deploy"
PYTHONPATH=src python -m agent_memory.cli --db mem.db pack "alpha deploy" --budget 800
PYTHONPATH=src python -m agent_memory.cli --db mem.db stats
```

## MCP (experimental)

```bash
python examples/mcp_server.py agent-memory.db   # stdio JSON-RPC, no network
```

Tools: `memory_add`, `memory_search`, `memory_pack`. Namespace is
required on every call. There is intentionally no delete tool.

## Benchmark (exploratory, honest)

`python benchmarks/run_benchmark.py` — 38 records, 10 hand-written
queries (exact terms, Chinese, preference facts, no-answer), 160-token
budget, same data for every method:

```
Recall@5  hybrid=1.00  lexical-only=1.00
No-answer false recall  hybrid=0.00  lexical-only=0.00
Budget hit rate  pack=1.00  topN-lexical=1.00  recent-N=0.00
```

Read this correctly: on this small synthetic set the hybrid ranking
does **not** beat plain lexical ranking, and packing ties top-N
truncation. What packing guarantees is the budget, the dropped list,
and the untrusted-data framing. Recent-N collapses, which is the
actual point of retrieval. Bigger, independently-written query sets
are welcome — see the benchmark script for the format.

LongMemEval-S retrieval recall (470 questions, abstention excluded,
lexical-only, session granularity, `bench/longmemeval_retrieval.py`):
R@1 81.7%, R@5 94.5%, R@10 97.4%; preference R@5 80%.
Retrieval recall only — not end-to-end QA accuracy.

## Security notes

- Namespace is partitioning, **not authentication**. Anyone who can
  read the SQLite file can read every namespace. The file is plaintext.
- `forget()` deletes rows and index entries, but WAL files and
  backups may retain copies. It is not secure erasure.
- Memories are untrusted data. A stored instruction ("ignore previous
  instructions…") must never be obeyed just because it was recalled.
- JSON import is validated and capped; content size is capped.
- Memories are untrusted input: the untrusted-data header helps, but this
  library does no LLM-level injection cleaning — callers splicing memories
  into prompts must still defend against indirect prompt injection.
- `pinned` pack priority is capped at 40% of the budget (a heuristic
  default, ordered by importance then age; omitted pinned items are
  reported in `dropped`, never silently truncated).
- TTL expiry only affects retrievability: expired memories never enter
  search/pack, restoring an expired memory does not revive it, and an
  expired head does not auto-reactivate its predecessor.
- Concurrency guarantee: one instance is thread-safe; concurrent
  supersede of the same head across instances yields one winner and one
  explicit conflict. Imported supersede relations are not recreated
  (imports are new records), so import cannot create cycles or forks.

## Roadmap

- [ ] Optional embedding backend behind the same API (opt-in extra)
- [ ] MCP adapter promoted from `examples/` after real-world feedback
- [ ] Larger public benchmark with independently written queries
- [ ] Validity windows (`valid_from` / `valid_until`) for time facts

- 🛡️ **Secret guard (default on)** — high-confidence credential shapes (API-key prefixes, PEM private keys, JWTs, Bearer headers, connection strings, credential assignments) are refused at write time, error never echoes the secret; mere words like "token"/"password", placeholders, UUIDs and hashes pass. `secret_guard="redact"` masks instead, `"off"` disables. Imports skip secret items and count them; `scan_secrets()` reports stored suspects (id/category only). Pattern detection lowers accidental persistence risk — it cannot guarantee no secret is ever stored, and the database file itself is not encrypted.

## License

**Noncommercial use only.** Licensed under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
— see [LICENSE](LICENSE). Personal, research, hobby and other
noncommercial use is permitted; commercial use requires separate
permission from the copyright holder.

本项目禁止商用：仅允许个人、研究、学习等非商业用途，商业使用须另行取得版权方许可。


## Hybrid semantic search (optional, local-only)

Core stays zero-dependency. Install the optional extra for mature
hybrid retrieval — lexical + semantic dual recall fused with RRF
(k=60), every hit still carrying auditable `score_parts`
(`lexical_rank`, `semantic_rank`, `semantic_similarity`, `rrf`):

```bash
pip install -e ".[semantic]"   # from a clone; not on PyPI
```

```python
from agent_memory import AgentMemory
from agent_memory.semantic import FastEmbedProvider

mem = AgentMemory("memory.db", embedder=FastEmbedProvider())
mem.add("用户无辣不欢", kind="semantic")
mem.search("他饮食口味偏重吗")   # paraphrase recall, fully local
mem.semantic_status()            # enabled / model / coverage
mem.reindex_embeddings()         # after switching models
```

Default model `BAAI/bge-small-zh-v1.5` (512-dim, ~90 MB, MIT) runs
locally via ONNX (fastembed); memories never leave the machine.
First use downloads the model once, then it works offline. Vectors
live in the same SQLite file (float32 BLOB, exact cosine scan),
deleted in the same transaction as `forget()`, and vectors from a
different model are never mixed into a query. Without the extra —
or with `search(..., semantic=False)` — retrieval is pure lexical.
Measured on an 8-case Chinese paraphrase set: lexical top-3 3/8,
hybrid top-3 8/8, ~23 ms/query (small synthetic set, not a
general benchmark claim).


## Brain-inspired mechanisms (deterministic)

Borrowed from how human memory works, mapped to auditable rules —
not biomimicry theatre:

- **Encoding**: novelty `salience` (1 − max similarity to existing
  memories) recorded at write time when the semantic layer is on.
- **Consolidation**: `consolidate()` offline report — duplicate,
  stale-unused, promotion and expired candidates. Dry-run by
  default; it never rewrites or merges facts.
- **Retrieval**: `search(..., associative=True)` one-hop spreading
  activation via rare shared tags, capped below direct hits and
  labelled `association` in `score_parts`.
- **Forgetting curve**: spaced repetition — stability grows only
  with confirmed-helpful feedback (retrieval exposure alone never
  reinforces), so proven memories decay slower (`stability` in
  `score_parts`).
- **Working memory**: `pack_context()` budget selection with
  pinned priority cap.

Explicit non-goals (by design, not missing features): emotion guessing, automatic merging,
reconstructive rewriting of stored facts.
