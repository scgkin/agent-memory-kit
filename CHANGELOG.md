# Changelog

## 0.2.0 — 2026-12-22

- Optional local semantic layer (`[semantic]` extra, fastembed +
  bge-small-zh-v1.5): lexical+semantic dual recall, RRF fusion,
  auditable score_parts, vectors in the same SQLite file, deleted
  with forget(), model isolation + reindex. Core stays zero-dep,
  memories never leave the machine.
- Speed: normalized dot product, 64-dim sketch two-stage scan,
  lexical candidate cap, query-vector LRU. 10k memories hybrid
  search ~113 ms locally measured.
- Smart, still deterministic: valid_from/as_of fact-time queries,
  usage reinforcement in score_parts, record_feedback (recorded,
  never auto-applied), similar() near-duplicate report,
  export_markdown audit snapshot.
- 37 tests. Roundtable-audited against mem0/Graphiti/Letta/
  LangMem/Cognee/Basic Memory; deliberately no LLM auto-extraction,
  no graph DB, no cloud sync.

## 0.1.0 — 2026-12-22

- Initial release: zero-dependency Python + SQLite long-term memory.
- Three memory kinds, explainable hybrid retrieval, explicit
  supersede/restore corrections, token-budget context packing with
  untrusted-data framing, namespace isolation, Chinese bigram search.
- CLI (add/search/pack/forget/restore/recent/prune/stats/duplicates/
  export/import) and an experimental stdio MCP adapter.
- Thread-safe single-instance access, WAL mode, strict input
  validation, import validated before writing.
- Licensed under PolyForm Noncommercial 1.0.0 — noncommercial use only.
