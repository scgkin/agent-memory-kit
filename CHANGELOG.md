# Changelog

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
