# Changelog

## 0.3.8
- Secret guard (default reject): high-confidence credential shapes refused at write time, never echoed; words/placeholders/UUIDs/hashes pass; redact/off modes; import skips+counts secret items; scan_secrets() read-only report. 55 tests.

## 0.3.7
- Fallback honesty + provenance: associative expansion requires a weak direct hit as seed; fully zero-hit queries return [] (documented, tested). Associative hits now carry score_parts provenance (seed_id/tag paths, max 8, truncated flag). Tests assert fallback_level=1 actually occurs and strong hits do not fall back. 48 tests.

## 0.3.6
- BM25-lite lexical relevance: IDF-weighted matched terms + mild length normalization (b=0.35, frozen default), replacing raw matched-token counting. LongMemEval-S retrieval recall (470 questions, lexical-only): R@5 88.1% -> 94.5%, preference R@5 50% -> 80%. Retrieval recall only, not QA accuracy.

## 0.3.5
- Stress-test fix: two-phase lexical search (token-index aggregate first); fuzzy search at 20k memories 600ms -> ~88ms p50.

## 0.3.4
- Design review fix: confidence-gated fallback trigger (not only empty), configurable min_similarity.

## 0.3.3
- Multi-stage fallback search (direct -> associative), labelled fallback_level; semantic similarity gate 0.30 prevents forced matches.

## 0.3.2
- Import dedupe: exact duplicates (namespace+kind+content) skipped by default.

## 0.3.1
- Audit fix: stability now grows only on confirmed-helpful feedback, never on retrieval exposure; removed exposure usage boost.

## 0.3.0 — 2026-12-22

- Brain-inspired, deterministic (design-audited): spaced-
  repetition stability (recalled memories decay slower, visible in
  score_parts), novelty salience at encoding, one-hop associative
  recall via rare shared tags (opt-in, capped below direct hits,
  labelled), consolidate() offline report (duplicates/stale/
  promotion/expired candidates, dry-run by default, never rewrites
  facts). Deliberately no emotion guessing, no auto-merge, no
  reconstructive rewriting.
- 41 tests.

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
- 37 tests. Design-audited against mem0/Graphiti/Letta/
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
