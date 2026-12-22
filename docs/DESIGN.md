# Design notes

This project was designed by comparing mature agent-memory systems
(mem0, Letta/MemGPT, Zep/Graphiti, LangMem) and deliberately choosing
the opposite end of the spectrum: a deterministic, local, auditable
baseline you can read in one sitting.

## Borrowed mechanisms (ideas, not code)

- **Scope isolation** (mem0's user/session/agent levels) → `namespace`.
  Partitioning only; it is not authentication.
- **ADD-only, never silently overwrite** (mem0) and **facts are
  invalidated, not deleted** (Graphiti) → explicit `supersede()` links
  with `restore()`; history stays queryable.
- **Provenance** (Graphiti episodes) → `source` field on every memory,
  shown in packed context.
- **Multi-signal ranking** (mem0 semantic+BM25+entity fusion) → a
  lexical version: relevance + importance + recency, with the score
  breakdown returned for audit.
- **Memory kinds** (LangMem semantic/episodic/procedural) → a `kind`
  field for organization/filtering. v1 does not pretend kinds have
  different lifecycles.
- **MCP safety warnings** (Graphiti's reference server has no auth) →
  the example adapter is stdio-only, requires namespace, and does not
  expose deletion.

## Deliberately not included

- No embeddings / vector DB / graph DB / LLM extraction: that is what
  mem0, Graphiti and Letta already do well. This kit is the baseline
  you can run offline with zero dependencies and fully explain.
- No automatic merging: near-duplicates are reported by
  `duplicates()`, never merged behind your back. Automatic merging
  destroys "who corrected whom".
- No "self-evolving / brain-like" claims. Scores are heuristics.

## Known limitations (honest list)

- Lexical retrieval misses paraphrases ("budget is tight" vs
  "经费不足"). Chinese uses unigram+bigram matching, not segmentation
  or semantics.
- Ranking weights (0.6/0.25/0.15) are defaults, not tuned optima;
  the benchmark includes an ablation so you can see their effect.
- `forget()` deletes rows, but WAL files/backups may retain copies.
  Not secure erasure. The database file is plaintext.
- Memories packed into a prompt are untrusted data. The header says
  so, but your agent must still treat them that way (stored prompt
  injection is a real risk in every memory system).
