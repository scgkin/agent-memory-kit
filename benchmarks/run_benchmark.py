"""Synthetic, reproducible benchmark — exploratory, not a universal claim.

Compares, on the same records and token budget:
  A) this kit's hybrid ranking + pack_context
  B) lexical-only ranking, top-N truncation
  C) most-recent-N (recency baseline)

Metrics: Recall@5, budget hit rate (relevant memory inside the packed
context), no-answer false recall. Dataset is hand-written and small;
treat results as a regression signal, not proof of real-world quality.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from agent_memory import AgentMemory, estimate_tokens

MEMORIES = [
    ("User prefers dark mode and large fonts in the editor", "semantic", 0.9),
    ("Project alpha deploy uses docker compose on the staging server", "procedural", 0.8),
    ("Budget cap for a single purchase is 500 yuan", "semantic", 0.85),
    ("用户偏好深色模式，字体要大", "semantic", 0.9),
    ("单次支出不超过500元，这是预算上限", "semantic", 0.85),
    ("Meeting moved to 10am on Tuesday for the alpha review", "episodic", 0.6),
    ("The alpha API rate limit is 100 requests per minute", "semantic", 0.7),
    ("Fixed the login bug by rotating the session secret", "episodic", 0.5),
    ("Weekly report goes out every Friday afternoon", "procedural", 0.4),
    ("User's cat is named Mochi and likes tuna", "semantic", 0.3),
    ("Server backup runs nightly at 3am to object storage", "procedural", 0.6),
    ("Alpha launch checklist: freeze, tag, deploy, announce", "procedural", 0.75),
] + [(f"Unrelated chatter note {i} about weather and lunch", "episodic", 0.2)
     for i in range(20)] + [
    (f"alpha deploy meeting notes {i} " +
     "rambling discussion about alpha deploy schedules and opinions " * 6,
     "episodic", 0.1) for i in range(6)]

# (query, substring a correct hit must contain or None, category)
QUERIES = [
    ("dark mode editor preference", "dark mode", "preference"),
    ("alpha deploy docker", "docker compose", "exact"),
    ("budget cap purchase", "500", "exact"),
    ("深色模式", "深色", "chinese"),
    ("预算上限", "500", "chinese"),
    ("alpha rate limit", "100 requests", "exact"),
    ("cat name", "Mochi", "exact"),
    ("backup schedule", "3am", "exact"),
    ("quantum teleportation research", None, "no-answer"),
    ("stock price prediction tomorrow", None, "no-answer"),
]

BUDGET = 160


def build() -> AgentMemory:
    mem = AgentMemory()
    for content, kind, imp in MEMORIES:
        mem.add(content, kind=kind, importance=imp, source="benchmark")
    return mem


def recall_at_5(mem, weights=(0.6, 0.25, 0.15)):
    hits = total = false_recall = no_answer = 0
    for query, needle, _cat in QUERIES:
        results = mem.search(query, limit=5, weights=weights)
        if needle is None:
            no_answer += 1
            if results:
                false_recall += 1
        else:
            total += 1
            if any(needle in r.content for r in results):
                hits += 1
    return hits / total, false_recall / max(1, no_answer)


def budget_hit_rate(mem, mode):
    hits = total = 0
    for query, needle, _cat in QUERIES:
        if needle is None:
            continue
        total += 1
        if mode == "pack":
            text = mem.pack_context(query, token_budget=BUDGET).text
        elif mode == "topn":
            lines, used = [], 0
            for r in mem.search(query, limit=20, weights=(1.0, 0.0, 0.0)):
                cost = estimate_tokens(r.content)
                if used + cost > BUDGET:
                    continue
                lines.append(r.content)
                used += cost
            text = "\n".join(lines)
        else:  # recent
            lines, used = [], 0
            for r in mem.recent(limit=50):
                cost = estimate_tokens(r.content)
                if used + cost > BUDGET:
                    continue
                lines.append(r.content)
                used += cost
            text = "\n".join(lines)
        if needle in text:
            hits += 1
    return hits / total


def main():
    mem = build()
    r_hybrid, f_hybrid = recall_at_5(mem)
    r_lex, f_lex = recall_at_5(mem, weights=(1.0, 0.0, 0.0))
    print(f"records={len(MEMORIES)} queries={len(QUERIES)} budget={BUDGET} tokens")
    print(f"Recall@5  hybrid={r_hybrid:.2f}  lexical-only={r_lex:.2f}")
    print(f"No-answer false recall  hybrid={f_hybrid:.2f}  lexical-only={f_lex:.2f}")
    print(f"Budget hit rate  pack={budget_hit_rate(mem, 'pack'):.2f}  "
          f"topN-lexical={budget_hit_rate(mem, 'topn'):.2f}  "
          f"recent-N={budget_hit_rate(mem, 'recent'):.2f}")
    by_cat = {}
    for query, needle, cat in QUERIES:
        results = mem.search(query, limit=5)
        ok = (not results) if needle is None else any(
            needle in r.content for r in results)
        hit, n = by_cat.get(cat, (0, 0))
        by_cat[cat] = (hit + ok, n + 1)
    for cat in sorted(by_cat):
        hit, n = by_cat[cat]
        print(f"  category {cat}: {hit}/{n}")
    print("Note: small hand-written synthetic set; exploratory only.")


if __name__ == "__main__":
    main()
