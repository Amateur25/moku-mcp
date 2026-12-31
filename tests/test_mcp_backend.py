"""Read-only MCP backend behavior, using temporary evidence libraries only."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import test_kb


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


class MokuBackendTest(unittest.TestCase):
    def setUp(self):
        self.fixture = test_kb.KnowledgeBaseTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.temp.cleanup)
        self.root = self.fixture.root
        self.fixture.source(text="# Official reference\n\nFirst evidence.\nSecond evidence.\n\nLast evidence.\n")
        maintenance = self.root / "maintenance"
        maintenance.mkdir()
        (maintenance / "coverage.md").write_text("# Coverage\n\nA verified snapshot; gaps remain.", encoding="utf-8")
        (maintenance / "update-procedure.md").write_text("# Update\n\nRun kb.py build and validate after updates.", encoding="utf-8")
        self.fixture.build()
        try:
            self.backend = importlib.import_module("mcp_backend").MokuKnowledgeBase(self.root)
        except ModuleNotFoundError as exc:
            self.fail(f"The read-only backend is not implemented: {exc}")

    def test_search_keeps_citations_scope_and_source_provenance(self):
        self.fixture.card("go", "Oscilloscope Go", "# Oscilloscope\n\nOscilloscope configuration.", models=["Moku:Go"])
        self.fixture.card("pro", "Oscilloscope Pro", "# Oscilloscope\n\nOscilloscope configuration.", models=["Moku:Pro"])
        self.fixture.card("shared", "Oscilloscope shared API", "# Oscilloscope\n\nOscilloscope configuration.")
        self.fixture.build()
        result = self.backend.search("示波器", model="moku_go", top=10)
        self.assertTrue(result["ok"])
        self.assertEqual(result["model_filter"], "Moku:Go")
        hits = {hit["document_id"]: hit for hit in result["results"]}
        self.assertNotIn("pro", hits)
        shared = hits["shared"]
        self.assertEqual(shared["models"], [])
        self.assertEqual(shared["model_scope"], "unknown")
        self.assertIn("unknown", shared["applicability_note"].lower())
        self.assertEqual(shared["citation"], "knowledge/instruments/shared.md:5-7")
        self.assertEqual(shared["source_ids"], ["src-reference"])
        self.assertEqual(shared["source_urls"], ["https://apis.liquidinstruments.com/src-reference"])
        self.assertEqual(shared["status"], "verified")
        self.assertEqual(shared["version_scope"], "unknown")
        self.assertEqual(shared["verified_at"], "2026-10-21")
        self.assertFalse(shared["text_truncated"])

    def test_search_bounds_text_without_losing_full_chunk_citation(self):
        self.fixture.card("long", "Long evidence", "# Long evidence\n\n" + "marker " * 1200)
        self.fixture.build()
        hit = next(hit for hit in self.backend.search("marker")["results"] if hit["document_id"] == "long")
        self.assertLessEqual(len(hit["text"]), 6000)
        self.assertTrue(hit["text_truncated"])
        self.assertEqual(hit["citation"], "knowledge/instruments/long.md:7-7")

    def test_bare_model_aliases_filter_explicit_hardware_scope(self):
        self.fixture.card("go", "Oscilloscope Go", "# Oscilloscope\n\nOscilloscope configuration.", models=["Moku:Go"])
        self.fixture.card("pro", "Oscilloscope Pro", "# Oscilloscope\n\nOscilloscope configuration.", models=["Moku:Pro"])
        self.fixture.build()
        result = self.backend.search("oscilloscope", model="Go", top=10)
        self.assertEqual(result["model_filter"], "Moku:Go")
        self.assertEqual([hit["document_id"] for hit in result["results"]], ["go"])

    def test_consolidated_pdf_go_search_excludes_delta_page(self):
        self.fixture.source("combined-network", text=test_kb.CONSOLIDATED_DATASHEET,
                            title="Datasheet-Neural Network official PDF",
                            source_type="official_instrument_datasheet_pdf",
                            models=["Moku:Delta", "Moku:Pro", "Moku:Lab", "Moku:Go"])
        self.fixture.build()
        hits = self.backend.search("shared_network_marker", model="Moku:Go", top=10)["results"]
        pages = [hit for hit in hits if hit["section"].startswith("PDF page")]
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["models"], ["Moku:Go"])
        self.assertIn("go_only_limit", pages[0]["text"])
        self.assertFalse(any("delta_only_limit" in hit["text"] for hit in hits))

    def test_consolidated_streamer_pdf_preserves_variant_title(self):
        self.fixture.source("combined-streamer", text=test_kb.STREAMER_DATASHEET,
                            title="Datasheet-Gigabit Streamer official PDF",
                            source_type="official_instrument_datasheet_pdf", models=["Moku:Delta"])
        self.fixture.build()
        hits = self.backend.search("Gbit/s", model="Moku:Delta", top=10)["results"]
        pages = {hit["section"]: hit for hit in hits if hit["section"].startswith("PDF page")}
        self.assertEqual(pages["PDF page 1 of 2"]["title"], "Moku:Delta Gigabit Streamer+ Datasheet")
        self.assertEqual(pages["PDF page 2 of 2"]["title"], "Moku:Delta Gigabit Streamer Datasheet")

    def test_invalid_arguments_are_value_errors(self):
        for query in ("", "   ", "x" * 1001, None, True):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.backend.search(query)
        for top in (0, 11, True, 1.5, "2"):
            with self.subTest(top=top), self.assertRaises(ValueError):
                self.backend.search("evidence", top=top)
        for model in ("unknown", "all", "Moku:Ultra", "", True, 1):
            with self.subTest(model=model), self.assertRaises(ValueError):
                self.backend.search("evidence", model=model)
        for kwargs in ({"start_line": True}, {"start_line": 0}, {"start_line": 99},
                       {"max_lines": True}, {"max_lines": 0}, {"max_lines": 201}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.backend.read_source("src-reference", **kwargs)

    def test_exact_line_reads_and_pagination_preserve_real_line_numbers(self):
        first = self.backend.read_source("src-reference", start_line=3, max_lines=2)
        self.assertEqual(first["text"], "First evidence.\nSecond evidence.")
        self.assertEqual((first["line_start"], first["line_end"], first["next_line"], first["total_lines"]), (3, 4, 5, 6))
        self.assertEqual(first["citation"], "sources/text/src-reference.md:3-4")
        last = self.backend.read_source("sources/text/src-reference.md", start_line=first["next_line"], max_lines=2)
        self.assertEqual(last["text"], "\nLast evidence.")
        self.assertEqual(last["citation"], "sources/text/src-reference.md:5-6")
        self.assertIsNone(last["next_line"])
        self.assertEqual(first["source_ids"], ["src-reference"])
        self.assertEqual(first["source_urls"], ["https://apis.liquidinstruments.com/src-reference"])
        self.assertEqual(first["model_scope"], "unknown")
        self.assertIn("unknown", first["applicability_note"].lower())

    def test_card_reads_can_include_metadata_and_preserve_version(self):
        card = self.fixture.card("scope", "Oscilloscope", "# Oscilloscope\n\nScope evidence.", models=["Moku:Go"])
        card.write_text(card.read_text(encoding="utf-8").replace('"version_scope": "unknown"', '"version_scope": "MokuOS 4.2"'), encoding="utf-8")
        self.fixture.build()
        result = self.backend.read_source("scope", max_lines=2)
        self.assertEqual(result["line_start"], 1)
        self.assertTrue(result["text"].startswith("```json\n"))
        self.assertEqual(result["version_scope"], "MokuOS 4.2")
        self.assertEqual(result["models"], ["Moku:Go"])

    def test_read_rejects_arbitrary_files_and_unsafe_paths(self):
        (self.root / "config.json").write_text("secret", encoding="utf-8")
        for document in ("../outside.md", "/absolute.md", "C:/private.md", "C:\\private.md", "sources\\text\\src-reference.md",
                         "sources/raw/src-reference.txt", "config.json", "maintenance/coverage.md", "missing", "", True):
            with self.subTest(document=document), self.assertRaises(ValueError):
                self.backend.read_source(document)

    def test_read_response_pages_by_character_budget_without_skipping_lines(self):
        self.fixture.source("large", text="\n".join(f"line-{i}:" + "x" * 1000 for i in range(1, 81)))
        self.fixture.build()
        first = self.backend.read_source("large", max_lines=200)
        self.assertLessEqual(len(json.dumps(first, ensure_ascii=False)), 32000)
        self.assertLess(first["line_end"], 80)
        second = self.backend.read_source("large", start_line=first["next_line"], max_lines=200)
        self.assertEqual(second["line_start"], first["line_end"] + 1)
        self.assertTrue(second["text"].startswith(f"line-{second['line_start']}:"))

    def test_a_single_over_budget_line_is_an_explicit_error(self):
        self.fixture.source("giant", text="x" * 33000)
        self.fixture.build()
        with self.assertRaisesRegex(ValueError, "(?i)(single|line).*(large|budget|limit|32000)"):
            self.backend.read_source("giant")

    def test_live_instance_refuses_stale_content_and_sees_rebuilt_additions(self):
        self.fixture.card("new", "New evidence", "# New evidence\n\nnew_uniquemarker.")
        for call in (lambda: self.backend.search("new_uniquemarker"), lambda: self.backend.read_source("src-reference")):
            with self.assertRaisesRegex(ValueError, "(?i)stale"):
                call()
        self.fixture.build()
        self.assertEqual(self.backend.search("new_uniquemarker")["results"][0]["document_id"], "new")
        self.assertIn("new_uniquemarker", self.backend.read_source("new")["text"])

    def test_tampered_source_or_index_refuses_search_and_read(self):
        source = self.root / "sources/text/src-reference.md"
        source.write_text("unsupported tampered evidence", encoding="utf-8")
        for call in (lambda: self.backend.search("evidence"), lambda: self.backend.read_source("src-reference")):
            with self.assertRaisesRegex(ValueError, "(?i)hash"):
                call()
        source.write_text("# Official reference\n\nFirst evidence.\nSecond evidence.\n\nLast evidence.\n", encoding="utf-8")
        path = self.root / "indexes/search-index.json"
        index = json.loads(path.read_text(encoding="utf-8"))
        index["chunks"][0]["text"] = "invented evidence"
        path.write_text(json.dumps(index), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "(?i)index.*hash"):
            self.backend.search("evidence")

    def test_rehashed_but_corrupt_citations_are_refused(self):
        path = self.root / "indexes/search-index.json"
        index = json.loads(path.read_text(encoding="utf-8"))
        index["chunks"][0]["line_start"] = 2
        encoded = json.dumps(index).encode("utf-8")
        path.write_bytes(encoded)
        (self.root / "indexes/search-index.sha256").write_text(hashlib.sha256(encoded).hexdigest(), encoding="ascii")
        with self.assertRaisesRegex(ValueError, "(?i)(index|citation)"):
            self.backend.search("evidence")

    def test_rehashed_index_cannot_redirect_search_using_fabricated_terms(self):
        path = self.root / "indexes/search-index.json"
        index = json.loads(path.read_text(encoding="utf-8"))
        index["chunks"][0]["terms"] = {"fabricatedquasarmarker": 100}
        index["chunks"][0]["length"] = 100
        index["document_frequency"] = {"fabricatedquasarmarker": 1}
        index["average_length"] = 100
        encoded = json.dumps(index).encode("utf-8")
        path.write_bytes(encoded)
        (self.root / "indexes/search-index.sha256").write_text(hashlib.sha256(encoded).hexdigest(), encoding="ascii")
        with self.assertRaisesRegex(ValueError, "(?i)(terms|lexical|derived)"):
            self.backend.search("fabricatedquasarmarker")

    def test_rehashed_index_cannot_manipulate_body_or_instrument_ranking(self):
        path = self.root / "indexes/search-index.json"
        original = path.read_bytes()
        for field, replacement in (("body_terms", ["frequency", "phase"]), ("instruments", ["oscilloscope"])):
            with self.subTest(field=field):
                index = json.loads(original)
                index["chunks"][0][field] = replacement
                encoded = json.dumps(index).encode("utf-8")
                path.write_bytes(encoded)
                (self.root / "indexes/search-index.sha256").write_text(hashlib.sha256(encoded).hexdigest(), encoding="ascii")
                with self.assertRaisesRegex(ValueError, field):
                    self.backend.search("evidence")

    def test_search_refuses_oversized_metadata_instead_of_dropping_provenance(self):
        self.fixture.card("huge-title", "evidence " + "x" * 100000, "# Evidence\n\nTechnical evidence.")
        self.fixture.build()
        with self.assertRaisesRegex(ValueError, "(?i)(metadata|provenance).*(96000|large|budget|limit)"):
            self.backend.search("evidence", top=1)

    def test_search_bounds_complete_payload_by_trimming_excerpts_explicitly(self):
        for i in range(10):
            self.fixture.card(f"budget-{i}", "budgetmarker " + "x" * 7000, "# Budget\n\n" + "budgetmarker " * 600)
        self.fixture.build()
        result = self.backend.search("budgetmarker", top=10)
        self.assertEqual(len(result["results"]), 10)
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 96000)
        for hit in result["results"]:
            self.assertTrue(hit["text_truncated"])
            self.assertTrue(hit["text_note"])
            self.assertEqual(hit["source_ids"], ["src-reference"])
            self.assertEqual(hit["source_urls"], ["https://apis.liquidinstruments.com/src-reference"])
            self.assertEqual(hit["title"], "budgetmarker " + "x" * 7000)

    def test_coverage_survives_broken_index_and_reports_only_validated_counts(self):
        failed = self.fixture.source("failed")
        failed.update(status="error", http_status=404, raw_path=None, text_path=None, sha256_raw=None,
                      sha256_text=None, final_url=None, error="HTTP 404")
        self.fixture.flush_manifest()
        self.fixture.card("card", "Evidence card", "# Evidence card\n\nEvidence.")
        self.fixture.build()
        good = self.backend.coverage()
        self.assertTrue(good["ok"])
        self.assertEqual((good["successful_sources"], good["failed_sources"], good["knowledge_documents"], good["documents"]), (1, 1, 1, 2))
        self.assertGreater(good["chunks"], 0)
        (self.root / "indexes/search-index.json").write_text("broken", encoding="utf-8")
        broken = self.backend.coverage()
        self.assertFalse(broken["ok"])
        self.assertTrue(broken["errors"])
        self.assertEqual(broken["successful_sources"], 1)
        self.assertIsNone(broken["documents"])
        self.assertIsNone(broken["chunks"])
        self.assertEqual(len(broken["corpus_fingerprint"]), 64)
        self.assertIn("gaps remain", broken["maintenance"]["coverage"]["text"])
        self.assertIn("build and validate", broken["maintenance"]["update_procedure"]["text"])

    def test_coverage_bounds_maintenance_text_and_reports_missing_guide(self):
        (self.root / "maintenance/coverage.md").write_text("a" * 50000, encoding="utf-8")
        (self.root / "maintenance/update-procedure.md").unlink()
        result = self.backend.coverage()
        self.assertTrue(result["maintenance"]["coverage"]["text_truncated"])
        self.assertLess(len(result["maintenance"]["coverage"]["text"]), 50000)
        self.assertTrue(result["warnings"])
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 32000)

    def test_coverage_corpus_errors_never_claim_invalid_documents_are_verified(self):
        path = self.root / "sources/text/src-reference.md"
        path.write_text("changed without updating source hash", encoding="utf-8")
        result = self.backend.coverage()
        self.assertFalse(result["ok"])
        self.assertIn("hash", " ".join(result["errors"]).lower())
        for field in ("successful_sources", "failed_sources", "knowledge_documents", "documents", "chunks"):
            self.assertIsNone(result[field])

    def test_missing_index_is_actionable_and_is_not_automatically_rebuilt(self):
        index = self.root / "indexes/search-index.json"
        index.unlink()
        with self.assertRaisesRegex(ValueError, "kb.py build"):
            self.backend.search("evidence")
        self.assertFalse(index.exists())
        self.assertFalse(self.backend.coverage()["ok"])

    def test_manifest_cannot_reclassify_configuration_or_raw_as_searchable_text(self):
        for relative in ("config.json", "sources/raw/src-reference.txt"):
            with self.subTest(relative=relative):
                path = self.root / relative
                path.write_text("private configuration marker", encoding="utf-8")
                self.fixture.sources[0]["text_path"] = relative
                self.fixture.sources[0]["sha256_text"] = hashlib.sha256(path.read_bytes()).hexdigest()
                if relative == "sources/raw/src-reference.txt":
                    self.fixture.sources[0]["sha256_raw"] = hashlib.sha256(path.read_bytes()).hexdigest()
                self.fixture.flush_manifest()
                self.fixture.build()
                with self.assertRaisesRegex(ValueError, "(?i)(scope|sources/text)"):
                    self.backend.search("private configuration")
                with self.assertRaises(ValueError):
                    self.backend.read_source("src-reference")
                diagnostics = self.backend.coverage()
                self.assertFalse(diagnostics["ok"])
                self.assertIsNone(diagnostics["successful_sources"])

    def test_index_directory_escape_preserves_corpus_diagnostics(self):
        with tempfile.TemporaryDirectory() as outside:
            original = self.root / "indexes"
            original.rename(self.root / "original-indexes")
            self._directory_link(original, Path(outside))
            diagnostics = self.backend.coverage()
            self.assertFalse(diagnostics["ok"])
            self.assertEqual(diagnostics["successful_sources"], 1)
            self.assertEqual(len(diagnostics["corpus_fingerprint"]), 64)
            self.assertIn("outside", " ".join(diagnostics["errors"]))

    def _directory_link(self, link, target):
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if os.name != "nt":
                raise
            result = subprocess.run(["powershell", "-NoProfile", "-Command",
                                     "New-Item -ItemType Junction -Path $env:MOKU_TEST_LINK -Target $env:MOKU_TEST_TARGET | Out-Null"],
                                    env={**os.environ, "MOKU_TEST_LINK": str(link), "MOKU_TEST_TARGET": str(target)},
                                    capture_output=True, text=True)
            if result.returncode:
                self.fail(f"Cannot create symlink/junction safety fixture: {exc}; {result.stderr}")
        self.addCleanup(lambda: link.rmdir() if os.path.lexists(link) else None)

    def test_symlink_escape_is_rejected_without_reading_outside(self):
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside) / "src-reference.md"
            target.write_text("outside private text", encoding="utf-8")
            saved = self.root / "sources/text"
            saved.rename(self.root / "sources/old-text")
            self._directory_link(saved, Path(outside))
            with self.assertRaises(ValueError):
                self.backend.read_source("src-reference")
            diagnostics = self.backend.coverage()
            self.assertFalse(diagnostics["ok"])
            self.assertNotIn("outside private text", json.dumps(diagnostics))


if __name__ == "__main__":
    unittest.main()
