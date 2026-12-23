import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent_memory import AgentMemory, estimate_tokens, tokenize


class TestAgentMemory(unittest.TestCase):
    def setUp(self):
        self.mem = AgentMemory()

    def tearDown(self):
        self.mem.close()

    def test_add_and_search_with_score_parts(self):
        self.mem.add("User prefers dark mode in the editor", kind="semantic",
                     tags=["preference"], importance=0.9)
        self.mem.add("Deployed version 1.2 on Friday", kind="episodic")
        hits = self.mem.search("dark mode preference")
        self.assertEqual(len(hits), 1)
        self.assertIn("dark mode", hits[0].content)
        self.assertEqual(set(hits[0].score_parts),
                         {"relevance", "importance", "recency", "stability", "confirmed_helpful", "fallback_level"})

    def test_namespace_isolation(self):
        self.mem.add("secret alpha project", namespace="alice")
        self.assertEqual(self.mem.search("alpha", namespace="bob"), [])
        self.assertEqual(len(self.mem.search("alpha", namespace="alice")), 1)

    def test_exact_duplicate_no_boost(self):
        a = self.mem.add("same fact", importance=0.5)
        b = self.mem.add("same fact", importance=0.9)
        self.assertEqual(a.id, b.id)
        self.assertEqual(b.importance, 0.5)
        self.assertEqual(self.mem.stats()["total"], 1)

    def test_supersede_and_restore(self):
        old = self.mem.add("User uses Vim as main editor", kind="semantic")
        new = self.mem.supersede(old.id, "User switched to VS Code as main editor")
        self.assertEqual(new.supersedes_id, old.id)
        hits = self.mem.search("main editor")
        self.assertEqual([h.id for h in hits], [new.id])
        history = self.mem.search("main editor", include_superseded=True)
        self.assertEqual(len(history), 2)
        self.assertTrue(self.mem.restore(old.id))
        hits = self.mem.search("main editor")
        self.assertEqual(len(hits), 1)  # single active head after restore
        self.assertIn("Vim", hits[0].content)

    def test_forget_is_physical(self):
        item = self.mem.add("temporary token abc123")
        self.assertTrue(self.mem.forget(item.id))
        self.assertIsNone(self.mem.get(item.id))
        self.assertEqual(self.mem.search("abc123"), [])
        self.assertNotIn("abc123", self.mem.export_json())

    def test_ttl_expiry(self):
        item = self.mem.add("expires soon", ttl_days=1)
        self.mem._conn.execute("UPDATE memories SET expires_at=0 WHERE id=?",
                               (item.id,))
        self.mem._conn.commit()
        self.assertEqual(self.mem.search("expires"), [])
        self.assertEqual(self.mem.prune_expired(), 1)

    def test_chinese_bigram_search(self):
        self.mem.add("用户偏好深色模式和大字体", kind="semantic")
        self.mem.add("明天上午十点开会讨论预算", kind="episodic")
        hits = self.mem.search("深色模式")
        self.assertEqual(len(hits), 1)
        self.assertIn("深色", hits[0].content)

    def test_pack_context_budget_and_untrusted_header(self):
        for i in range(30):
            self.mem.add(f"project alpha note {i} " + "detail " * 20,
                         importance=0.5)
        pack = self.mem.pack_context("project alpha", token_budget=200)
        self.assertLessEqual(pack.tokens_used, 220)
        self.assertIn("untrusted data", pack.text)
        self.assertTrue(pack.dropped)

    def test_duplicates_report_only(self):
        self.mem.add("the deploy script needs docker compose up")
        self.mem.add("the deploy script needs docker compose up now")
        pairs = self.mem.duplicates(threshold=0.7)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(self.mem.stats()["total"], 2)  # nothing merged

    def test_export_import_roundtrip_and_validation(self):
        self.mem.add("roundtrip fact", kind="semantic", tags=["x"])
        payload = self.mem.export_json()
        other = AgentMemory()
        self.assertEqual(other.import_json(payload), 1)
        self.assertEqual(len(other.search("roundtrip")), 1)
        with self.assertRaises(ValueError):
            other.import_json('[{"nope": 1}]')
        with self.assertRaises(ValueError):
            other.import_json('{"not": "a list"}')
        other.close()

    def test_persistence_across_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mem.db")
            with AgentMemory(path) as m:
                m.add("persistent fact about alpha")
            with AgentMemory(path) as m:
                self.assertEqual(len(m.search("alpha")), 1)

    def test_importance_ranking_and_no_answer(self):
        self.mem.add("alpha low", importance=0.1)
        self.mem.add("alpha high", importance=0.95)
        hits = self.mem.search("alpha")
        self.assertIn("high", hits[0].content)
        self.assertEqual(self.mem.search("zzzqqq nonexistent"), [])

    def test_tokenize_and_estimate(self):
        self.assertIn("深色", tokenize("深色模式"))
        self.assertGreater(estimate_tokens("hello world"), 0)
        self.assertEqual(estimate_tokens(""), 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.mem.add("   ")
        with self.assertRaises(ValueError):
            self.mem.add("x", kind="bogus")
        with self.assertRaises(KeyError):
            self.mem.supersede("missing", "new")


    def test_input_validation(self):
        for bad in (lambda: self.mem.add(123),
                    lambda: self.mem.add("x", tags="oops"),
                    lambda: self.mem.add("x", tags=[1]),
                    lambda: self.mem.add("x", importance=float("nan")),
                    lambda: self.mem.add("x", ttl_days=0),
                    lambda: self.mem.add("x", namespace=""),
                    lambda: self.mem.search("x", limit=-1),
                    lambda: self.mem.search("x", kind="bogus"),
                    lambda: self.mem.search("x", weights=(0, 0, 0)),
                    lambda: self.mem.pack_context("x", token_budget=-5),
                    lambda: self.mem.duplicates(threshold=2)):
            with self.assertRaises(ValueError):
                bad()

    def test_import_is_validated_before_writing(self):
        payload = ('[{"content": "good one"},'
                   ' {"content": "bad", "importance": "high"}]')
        with self.assertRaises(ValueError):
            self.mem.import_json(payload)
        self.assertEqual(self.mem.stats()["total"], 0)  # nothing half-written

    def test_concurrent_writes_from_threads(self):
        import threading
        errors = []
        def worker(n):
            try:
                for i in range(25):
                    self.mem.add(f"thread {n} note {i} alpha")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for th in threads: th.start()
        for th in threads: th.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.mem.stats()["total"], 100)

    def test_score_memory_pure_function(self):
        from agent_memory import score_memory
        score, parts = score_memory(1.0, 0.5, 0.0, 30.0, (0.6, 0.25, 0.15))
        self.assertEqual(parts, {"relevance": 1.0, "importance": 0.5,
                                 "recency": 1.0})
        self.assertAlmostEqual(score, 0.875)
        older, _ = score_memory(1.0, 0.5, 30.0, 30.0, (0.6, 0.25, 0.15))
        self.assertLess(older, score)

    def test_search_limit_zero_and_recent(self):
        self.mem.add("alpha one")
        self.mem.add("alpha two")
        self.assertEqual(self.mem.search("alpha", limit=0), [])
        self.assertEqual(len(self.mem.recent(limit=1)), 1)


    def test_restore_cascades_downstream_chain(self):
        a = self.mem.add("editor is vim")
        b = self.mem.supersede(a.id, "editor is emacs")
        c = self.mem.supersede(b.id, "editor is vscode")
        self.assertTrue(self.mem.restore(a.id))
        active = [i.content for i in self.mem.search("editor")]
        self.assertEqual(active, ["editor is vim"])
        self.assertEqual(self.mem.get(c.id).status, "superseded")

    def test_forget_successor_reactivates_predecessor(self):
        a = self.mem.add("theme is light")
        b = self.mem.supersede(a.id, "theme is dark")
        self.assertTrue(self.mem.forget(b.id))
        self.assertEqual(self.mem.get(a.id).status, "active")
        self.assertIsNone(self.mem.get(a.id).superseded_by_id)

    def test_supersede_rejects_non_active_and_cross_namespace(self):
        a = self.mem.add("fact one")
        b = self.mem.supersede(a.id, "fact two")
        with self.assertRaises(ValueError):
            self.mem.supersede(a.id, "fact three")
        with self.assertRaises(ValueError):
            self.mem.supersede(b.id, "fact x", namespace="other")

    def test_explain_and_forget_preview(self):
        a = self.mem.add("deploy uses docker", source="chat")
        b = self.mem.supersede(a.id, "deploy uses podman", source="chat")
        info = self.mem.explain(b.id)
        self.assertEqual(info["supersedes_chain"][0]["id"], a.id)
        preview = self.mem.forget_preview(b.id)
        self.assertEqual(preview["predecessor_reactivated"], a.id)
        self.assertIsNone(self.mem.explain("nope"))

    def test_import_atomic_on_bad_kind(self):
        with self.assertRaises(ValueError):
            self.mem.import_json(
                '[{"content": "good"}, {"content": "bad", "kind": "bogus"}]')
        self.assertEqual(self.mem.stats()["total"], 0)

    def test_pinned_pack_capped_and_reported(self):
        self.mem.add("pinned rule " + "x " * 200, pinned=True, importance=1.0)
        self.mem.add("alpha project fact", importance=0.9)
        pack = self.mem.pack_context("alpha project", token_budget=300)
        self.assertTrue(any("alpha project" in i.content for i in pack.items))
        self.assertLessEqual(pack.tokens_used, 300)

    def test_two_instances_same_db(self):
        import tempfile, os
        path = os.path.join(tempfile.mkdtemp(), "m.db")
        m1, m2 = AgentMemory(path), AgentMemory(path)
        a = m1.add("shared fact alpha")
        b = m2.supersede(a.id, "shared fact beta")
        self.assertEqual(m1.get(a.id).status, "superseded")
        self.assertEqual(len(m1.search("shared fact")), 1)
        m1.close(); m2.close()


    def test_concurrent_supersede_single_winner(self):
        import os, tempfile, threading
        path = os.path.join(tempfile.mkdtemp(), "m.db")
        seed = AgentMemory(path)
        a = seed.add("shared head fact")
        seed.close()
        results = []
        def worker(n):
            m = AgentMemory(path)
            try:
                m.supersede(a.id, f"shared head fact v{n}")
                results.append("ok")
            except ValueError:
                results.append("conflict")
            finally:
                m.close()
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(2)]
        for th in threads: th.start()
        for th in threads: th.join()
        self.assertEqual(sorted(results), ["conflict", "ok"])
        check = AgentMemory(path)
        self.assertEqual(len(check.search("shared head")), 1)
        check.close()

    def test_expired_restore_stays_unsearchable(self):
        a = self.mem.add("seasonal fact alpha", ttl_days=1)
        b = self.mem.supersede(a.id, "seasonal fact beta")
        self.mem._conn.execute("UPDATE memories SET expires_at=0 WHERE id=?",
                               (a.id,))
        self.mem._conn.commit()
        self.assertTrue(self.mem.restore(a.id))
        self.assertEqual(self.mem.search("seasonal fact"), [])
        self.assertTrue(self.mem.explain(a.id)["expired"])

    def test_random_operation_sequence_invariants(self):
        import random
        rng = random.Random(42)
        ids = [self.mem.add(f"chain fact {i} alpha").id for i in range(5)]
        for step in range(60):
            op, target = rng.choice(["supersede", "restore", "forget"]), rng.choice(ids)
            try:
                if op == "supersede":
                    ids.append(self.mem.supersede(
                        target, f"chain fact step {step} alpha").id)
                elif op == "restore":
                    self.mem.restore(target)
                else:
                    self.mem.forget(target)
            except (ValueError, KeyError):
                pass
            for mid in ids:  # no dangling references ever
                item = self.mem.get(mid)
                if item and item.superseded_by_id:
                    self.assertIsNotNone(self.mem.get(item.superseded_by_id))


if __name__ == "__main__":
    unittest.main()


class TestMcpAdapter(unittest.TestCase):
    def test_mcp_tools_and_namespace_required(self):
        import importlib.util
        path = os.path.join(os.path.dirname(__file__), "..", "examples", "mcp_server.py")
        spec = importlib.util.spec_from_file_location("mcp_server", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mem = AgentMemory()
        init = mod.handle(mem, {"id": 1, "method": "initialize"})
        self.assertIn("serverInfo", init["result"])
        tools = mod.handle(mem, {"id": 2, "method": "tools/list"})
        names = [t["name"] for t in tools["result"]["tools"]]
        self.assertEqual(names, ["memory_add", "memory_search", "memory_pack"])
        denied = mod.handle(mem, {"id": 3, "method": "tools/call", "params": {
            "name": "memory_search", "arguments": {"query": "x"}}})
        self.assertIn("error", denied)
        mem.close()


class FakeEmbedder:
    """Deterministic concept vectors: paraphrases share a concept."""
    model_id = "fake-test"
    dim = 3
    CONCEPTS = [("川菜", "无辣不欢"), ("猫", "喵星人"), ("咖啡", "拿铁")]

    def embed(self, texts):
        out = []
        for t in texts:
            out.append([1.0 if any(w in t for w in c) else 0.0
                        for c in self.CONCEPTS])
        return out


class TestSemanticLayer(unittest.TestCase):
    def setUp(self):
        self.mem = AgentMemory(embedder=FakeEmbedder())
        self.mem.add("他无辣不欢", kind="semantic")
        self.mem.add("家里养了喵星人", kind="semantic")

    def tearDown(self):
        self.mem.close()

    def test_paraphrase_recall_via_semantic(self):
        hits = self.mem.search("爱吃川菜吗")
        self.assertTrue(hits and "无辣不欢" in hits[0].content)
        self.assertIsNotNone(hits[0].score_parts["semantic_rank"])

    def test_semantic_off_is_pure_lexical(self):
        hits = self.mem.search("爱吃川菜吗", semantic=False)
        self.assertFalse(any("无辣不欢" in h.content for h in hits))

    def test_forget_removes_vector_and_status(self):
        self.assertEqual(self.mem.semantic_status()["embedded"], 2)
        item = self.mem.search("喵星人")[0]
        self.mem.forget(item.id)
        self.assertEqual(self.mem.semantic_status()["embedded"], 1)

    def test_reindex_and_model_isolation(self):
        self.assertEqual(self.mem.reindex_embeddings(), 2)
        self.mem.embedder = FakeEmbedder()
        self.mem.embedder.model_id = "other-model"
        hits = self.mem.search("爱吃川菜吗")  # old vectors not mixed
        self.assertFalse(any(h.score_parts.get("semantic_rank")
                             for h in hits))


class TestSmartLayer(unittest.TestCase):
    def test_valid_from_as_of(self):
        mem = AgentMemory()
        mem.add("用户搬到成都", valid_from=2000.0)
        mem.add("用户住在自贡", valid_from=1000.0)
        hits = mem.search("用户", as_of=1500.0)
        self.assertEqual([h.content for h in hits], ["用户住在自贡"])
        mem.close()

    def test_feedback_and_markdown_export(self):
        mem = AgentMemory()
        item = mem.add("用户喜欢拿铁", source="chat")
        self.assertTrue(mem.record_feedback(item.id, True))
        self.assertFalse(mem.record_feedback("missing", True))
        self.assertEqual(mem.stats()["feedback"],
                         {"helpful": 1, "total": 1})
        md = mem.export_markdown()
        self.assertIn("用户喜欢拿铁", md)
        self.assertIn("source=chat", md)
        mem.close()

    def test_similar_near_duplicates(self):
        mem = AgentMemory(embedder=FakeEmbedder())
        a = mem.add("他无辣不欢")
        mem.add("爱吃川菜的人")
        mem.add("家里养了喵星人")
        sims = mem.similar(a.id, threshold=0.9)
        self.assertEqual(len(sims), 1)
        self.assertIn("川菜", sims[0]["content"])
        mem.close()


class TestImportDedupe(unittest.TestCase):
    def test_import_skips_exact_duplicates(self):
        mem = AgentMemory()
        mem.add("用户偏好深色模式", kind="semantic")
        payload = mem.export_json()
        self.assertEqual(mem.import_json(payload), 0)  # all duplicates
        self.assertEqual(mem.import_json(payload, dedupe=False), 1)
        mem.close()


class TestFallback(unittest.TestCase):
    def test_fallback_labels_and_no_forced_match(self):
        mem = AgentMemory()
        mem.add("项目用 PostgreSQL 数据库", tags=["proj-x"])
        mem.add("项目部署在香港机房", tags=["proj-x"])
        hits = mem.search("PostgreSQL")
        self.assertTrue(hits)
        self.assertEqual(hits[0].score_parts["fallback_level"], 0)
        self.assertEqual(mem.search("zzzqqq"), [])
        mem.close()


class TestBrainInspired(unittest.TestCase):
    def test_stability_grows_only_with_confirmed_feedback(self):
        mem = AgentMemory()
        item = mem.add("用户偏好深色模式")
        mem._conn.execute(
            "UPDATE memories SET access_count=20 WHERE id=?", (item.id,))
        mem._conn.commit()
        # Exposure alone must not raise stability (audit finding).
        self.assertEqual(mem.search("深色模式")[0].score_parts["stability"], 1.0)
        for _ in range(5):
            mem.record_feedback(item.id, helpful=True)
        self.assertGreater(mem.search("深色模式")[0].score_parts["stability"], 2.0)
        mem.close()

    def test_associative_one_hop_capped(self):
        mem = AgentMemory()
        mem.add("项目用 PostgreSQL 数据库", tags=["proj-x"])
        mem.add("项目部署在自贡机房", tags=["proj-x"])
        mem.add("无关的天气记录", tags=["weather"])
        hits = mem.search("PostgreSQL", associative=True)
        contents = [h.content for h in hits]
        self.assertIn("项目部署在自贡机房", contents)
        self.assertNotIn("无关的天气记录", contents)
        assoc = [h for h in hits if "association" in h.score_parts]
        direct = [h for h in hits if "association" not in h.score_parts]
        self.assertLess(assoc[0].score, direct[0].score)
        mem.close()

    def test_consolidate_report_only(self):
        mem = AgentMemory()
        mem.add("旧的情节记录")
        report = mem.consolidate()
        self.assertTrue(report["dry_run"])
        self.assertEqual(mem.stats()["total"], 1)  # nothing deleted
        mem.close()

    def test_salience_novelty_at_encoding(self):
        mem = AgentMemory(embedder=FakeEmbedder())
        first = mem.add("他无辣不欢")
        second = mem.add("爱吃川菜的人")
        self.assertEqual(first.metadata["salience"], 1.0)
        self.assertLess(second.metadata["salience"], 0.5)
        mem.close()

class TestBM25Lite(unittest.TestCase):
    def test_rare_term_outweighs_common(self):
        mem = AgentMemory()
        for i in range(20):
            mem.add(f"common topic record number {i}")
        mem.add("common zanzibar quirk")
        hits = mem.search("common zanzibar")
        self.assertIn("zanzibar", hits[0].content)
        mem.close()

    def test_idf_positive_small_corpus(self):
        from agent_memory.scoring import idf
        self.assertGreater(idf(1, 1), 0)
        self.assertGreater(idf(100, 1), idf(100, 50))

class TestFallbackProvenance(unittest.TestCase):
    def test_zero_hit_returns_empty_no_seeding(self):
        mem = AgentMemory()
        mem.add("sqlite wal checkpoint notes", tags=["sqlite"])
        self.assertEqual(mem.search("zzzqqq nonexistenttopic"), [])
        mem.close()

    def test_fallback_level_1_and_provenance(self):
        mem = AgentMemory()
        seed = mem.add("alpha bravo charlie delta echo foxtrot golf hotel",
                       tags=["rarelink"])
        mem.add("completely different words here", tags=["rarelink"])
        hits = mem.search("alpha zzzqqq yyywww xxxvvv")
        assoc = [h for h in hits if h.score_parts.get("fallback_level") == 1]
        self.assertTrue(assoc, "fallback_level=1 must actually occur")
        prov = assoc[0].score_parts["provenance"]
        self.assertTrue(any(p["seed_id"] == seed.id and p["tag"] == "rarelink"
                            for p in prov))
        self.assertFalse(assoc[0].score_parts["provenance_truncated"])
        mem.close()

    def test_strong_hit_no_fallback(self):
        mem = AgentMemory()
        mem.add("sqlite wal checkpoint", tags=["rarelink"])
        mem.add("other content entirely", tags=["rarelink"])
        hits = mem.search("sqlite wal checkpoint")
        self.assertTrue(all(h.score_parts.get("fallback_level", 0) == 0
                            for h in hits))
        mem.close()

class TestSecretGuard(unittest.TestCase):
    def test_rejects_api_key_no_echo(self):
        mem = AgentMemory()
        with self.assertRaises(Exception) as cm:
            mem.add("key is sk-" + "a" * 30)
        self.assertNotIn("a" * 30, str(cm.exception))
        mem.close()

    def test_words_alone_pass(self):
        mem = AgentMemory()
        mem.add("I use a password manager; JWT token has three parts")
        mem.add("commit 0123456789abcdef0123456789abcdef01234567 noted")
        mem.close()

    def test_placeholder_passes(self):
        mem = AgentMemory()
        mem.add("set api_key=your_api_key_here in the template")
        mem.close()

    def test_connection_string_rejected(self):
        mem = AgentMemory()
        with self.assertRaises(Exception):
            mem.add("db at postgres://user:s3cretpass@host:5432/db")
        mem.close()

    def test_redact_mode(self):
        mem = AgentMemory(secret_guard="redact")
        item = mem.add("key is sk-" + "b" * 30 + " for staging")
        self.assertNotIn("b" * 30, item.content)
        self.assertIn("REDACTED", item.content)
        mem.close()

    def test_import_skips_secrets(self):
        import json as _json
        mem = AgentMemory()
        n = mem.import_json(_json.dumps([
            {"content": "normal memory"},
            {"content": "token ghp_" + "c" * 30}]))
        self.assertEqual(n, 1)
        self.assertEqual(mem.last_import_skipped_secrets, 1)
        mem.close()

    def test_hex_in_credential_field_blocked(self):
        mem = AgentMemory()
        with self.assertRaises(Exception):
            mem.add("password = " + "a1" * 32)
        mem.add("checksum " + "a1" * 32 + " noted")
        mem.close()

    def test_scan_secrets_report_only(self):
        mem = AgentMemory(secret_guard="off")
        mem.add("old key sk-" + "d" * 30)
        report = mem.scan_secrets()
        self.assertEqual(len(report), 1)
        self.assertNotIn("d" * 30, str(report))
        mem.close()
