"""Behavioral retrieval tests. Run: python -m unittest discover -s tests -v."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "kb.py"

CONSOLIDATED_DATASHEET = """# Neural Network PDF text extraction

## PDF page 1 of 4

Moku:Delta Instrument Datasheet
Neural Network
shared_network_marker delta_only_limit

## PDF page 2 of 4

Moku:Pro Instrument Datasheet
Neural Network
shared_network_marker pro_only_limit

## PDF page 3 of 4

Moku:Lab Instrument Datasheet
Neural Network
shared_network_marker lab_only_limit

## PDF page 4 of 4

Moku:Go Instrument Datasheet
Neural Network
shared_network_marker go_only_limit
"""

STREAMER_DATASHEET = """# Gigabit Streamer PDF text extraction

## PDF page 1 of 2

Moku:Delta Instrument Datasheet
Gigabit Streamer+
Data rate: 80 Gbit/s

## PDF page 2 of 2

Moku:Delta Instrument Datasheet
Gigabit Streamer
Data rate: 5 Gbit/s
"""


class KnowledgeBaseTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "sources/manifests").mkdir(parents=True)
        (self.root / "knowledge/instruments").mkdir(parents=True)
        self.sources = []

    def source(self, ident="src-reference", text="# Official reference\n\nGeneral evidence.\n", **extra):
        raw = self.root / f"sources/raw/{ident}.txt"
        normalized = self.root / f"sources/text/{ident}.md"
        raw.parent.mkdir(parents=True, exist_ok=True)
        normalized.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(text, encoding="utf-8")
        normalized.write_text(text, encoding="utf-8")
        record = {
            "id": ident, "url": f"https://apis.liquidinstruments.com/{ident}",
            "final_url": f"https://apis.liquidinstruments.com/{ident}",
            "title": ident, "source_type": "official_api_html", "retrieved_at": "2026-10-21T12:00:00+08:00",
            "status": "ok", "http_status": 200, "raw_path": raw.relative_to(self.root).as_posix(),
            "text_path": normalized.relative_to(self.root).as_posix(),
            "sha256_raw": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "sha256_text": hashlib.sha256(normalized.read_bytes()).hexdigest(),
        }
        record.update(extra)
        self.sources.append(record)
        self.flush_manifest()
        return record

    def flush_manifest(self):
        (self.root / "sources/manifests/test.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.sources), encoding="utf-8")

    def card(self, ident, title, text, models=None, source_ids=None, aliases=None):
        meta = {
            "id": ident, "title": title, "kind": "instrument", "models": models or [],
            "aliases": aliases or [], "source_ids": ["src-reference"] if source_ids is None else source_ids,
            "status": "verified", "verified_at": "2026-10-21", "version_scope": "unknown",
        }
        path = self.root / f"knowledge/instruments/{ident}.md"
        path.write_text("```json\n" + json.dumps(meta, ensure_ascii=False) + "\n```\n\n" + text, encoding="utf-8")
        return path

    def cli(self, *args, code=0):
        result = subprocess.run([sys.executable, str(TOOL), "--root", str(self.root), *args, "--json"],
                                text=True, encoding="utf-8", capture_output=True,
                                env={**os.environ, "PYTHONUTF8": "1"})
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            self.fail("CLI did not return JSON: " + result.stdout + result.stderr)

    def build(self):
        return self.cli("build")

    def test_build_indexes_evidence_and_excludes_agent_maintenance_noise(self):
        self.source(text="# API\n\nThe official reference supports waveform configuration.\n")
        self.card("waveform", "Waveform Generator", "# Waveform Generator\n\nGenerate a sine wave.")
        (self.root / "AGENTS.md").write_text("secretmaintenancekeyword", encoding="utf-8")
        (self.root / "maintenance").mkdir()
        (self.root / "maintenance/log.md").write_text("secretmaintenancekeyword", encoding="utf-8")
        result = self.build()
        self.assertEqual(result["documents"], 2)
        self.assertEqual(self.cli("search", "secretmaintenancekeyword")["results"], [])
        self.assertTrue((self.root / "indexes/search-index.json").is_file())

    def test_card_bibliography_does_not_displace_diagnostic_content(self):
        self.source()
        self.card("diagnosis", "Connection diagnosis",
                  "# Connection diagnosis\n\nCheck the current IP.\n\n## 来源\n\n"
                  "citation_only_marker citation_only_marker citation_only_marker")
        self.build()
        self.assertEqual(self.cli("search", "citation_only_marker")["results"], [])
        self.assertEqual(self.cli("search", "current IP")["results"][0]["document_id"], "diagnosis")

    def test_chinese_instrument_queries_disambiguate_arbitrary_and_standard_waveform(self):
        self.source()
        self.card("waveform", "Waveform Generator", "# Waveform Generator\n\nConfigure sine, square and ramp output.")
        self.card("arbitrary", "Arbitrary Waveform Generator", "# Arbitrary Waveform Generator\n\nUpload samples of a custom waveform.")
        self.build()
        for query, want in [("任意波形发生器怎么上传波形", "arbitrary"), ("波形发生器输出正弦波", "waveform"),
                            ("Arbitrary Waveform Generator upload", "arbitrary")]:
            with self.subTest(query=query):
                found = self.cli("search", query)
                self.assertEqual(found["results"][0]["document_id"], want)

    def test_frequency_response_alias_ranks_analyzer_above_spectrum(self):
        self.source()
        self.card("fra", "Frequency Response Analyzer", "# Frequency Response Analyzer\n\nMeasure gain and phase over swept frequency.")
        self.card("spectrum", "Spectrum Analyzer", "# Spectrum Analyzer\n\nMeasure signal power versus frequency.")
        self.build()
        for query in ["频响分析仪扫频", "FRA gain phase", "Frequency Response Analyzer"]:
            with self.subTest(query=query):
                self.assertEqual(self.cli("search", query)["results"][0]["document_id"], "fra")

    def test_chinese_aliases_retrieve_all_sixteen_official_instruments(self):
        self.source()
        cases = [
            ("Oscilloscope", "示波器"), ("Spectrum Analyzer", "频谱分析仪"),
            ("Frequency Response Analyzer", "波特图"), ("Lock-in Amplifier", "锁相放大器"),
            ("Phasemeter", "相位计"), ("Logic Analyzer Pattern Generator", "码型发生器"),
            ("Time & Frequency Analyzer", "时间频率分析仪"), ("Data Logger", "数据记录仪"),
            ("Waveform Generator", "波形发生器"), ("Arbitrary Waveform Generator", "AWG"),
            ("PID Controller", "PID控制器"), ("Digital Filter Box", "数字滤波器"),
            ("FIR Filter Builder", "FIR滤波器"), ("Laser Lock Box", "激光锁定"),
            ("Gigabit Streamer", "千兆流式传输"), ("Neural Network", "神经网络"),
        ]
        for i, (english, _) in enumerate(cases):
            self.card(f"instrument-{i}", english, f"# {english}\n\nOfficial instrument reference.")
        self.build()
        for i, (_, query) in enumerate(cases):
            with self.subTest(query=query):
                hits = self.cli("search", query)["results"]
                self.assertTrue(hits)
                self.assertEqual(hits[0]["document_id"], f"instrument-{i}")

    def test_model_filter_excludes_conflicting_models_and_labels_unknown_and_all(self):
        self.source()
        self.card("go", "Oscilloscope Go", "# Oscilloscope\n\noscilloscope channel configuration", models=["Moku:Go"])
        self.card("pro", "Oscilloscope Pro", "# Oscilloscope\n\noscilloscope channel configuration", models=["Moku:Pro"])
        self.card("unknown", "Oscilloscope shared API", "# Oscilloscope\n\noscilloscope channel configuration")
        self.card("all", "Oscilloscope common concepts", "# Oscilloscope\n\noscilloscope channel configuration", models=["all"])
        self.build()
        found = self.cli("search", "oscilloscope", "--model", "Moku:Go", "--top", "10")
        cards = {r["document_id"]: r for r in found["results"]}
        self.assertIn("go", cards)
        self.assertNotIn("pro", cards)
        self.assertEqual(cards["unknown"]["model_scope"], "unknown")
        self.assertEqual(cards["all"]["model_scope"], "all")

    def test_consolidated_pdf_go_search_excludes_delta_page(self):
        self.source("combined-network", text=CONSOLIDATED_DATASHEET,
                    title="Datasheet-Neural Network official PDF", source_type="official_instrument_datasheet_pdf",
                    models=["Moku:Delta", "Moku:Pro", "Moku:Lab", "Moku:Go"])
        self.build()
        hits = self.cli("search", "shared_network_marker", "--model", "Moku:Go", "--top", "10")["results"]
        pages = [hit for hit in hits if hit["section"].startswith("PDF page")]
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["models"], ["Moku:Go"])
        self.assertIn("go_only_limit", pages[0]["text"])
        self.assertFalse(any("delta_only_limit" in hit["text"] for hit in hits))

    def test_consolidated_streamer_pdf_labels_each_variant(self):
        self.source("combined-streamer", text=STREAMER_DATASHEET,
                    title="Datasheet-Gigabit Streamer official PDF", source_type="official_instrument_datasheet_pdf",
                    models=["Moku:Delta"])
        self.build()
        hits = self.cli("search", "Gbit/s", "--model", "Moku:Delta", "--top", "10")["results"]
        pages = {hit["section"]: hit for hit in hits if hit["section"].startswith("PDF page")}
        self.assertEqual(pages["PDF page 1 of 2"]["title"], "Moku:Delta Gigabit Streamer+ Datasheet")
        self.assertIn("80 Gbit/s", pages["PDF page 1 of 2"]["text"])
        self.assertEqual(pages["PDF page 2 of 2"]["title"], "Moku:Delta Gigabit Streamer Datasheet")
        self.assertIn("5 Gbit/s", pages["PDF page 2 of 2"]["text"])

    def test_search_exposes_saved_line_citations_and_official_source_provenance(self):
        source = self.source()
        self.card("lockin", "Lock-in Amplifier", "# Lock-in Amplifier\n\nSet the time constant for a lock-in measurement.", models=["Moku:Pro"])
        self.build()
        hit = self.cli("search", "锁相放大器时间常数")["results"][0]
        self.assertEqual(hit["path"], "knowledge/instruments/lockin.md")
        self.assertEqual(hit["line_start"], 5)
        self.assertEqual(hit["line_end"], 7)
        self.assertEqual(hit["source_ids"], ["src-reference"])
        self.assertEqual(hit["source_urls"], [source["url"]])
        self.assertEqual(hit["status"], "verified")
        self.assertEqual(hit["version_scope"], "unknown")

    def test_long_fenced_example_is_not_split_and_keeps_original_line_numbers(self):
        self.source()
        code = "```python\n" + "\n".join(f"value_{i} = {i}" for i in range(350)) + "\nunique_code_marker = 42\n```"
        self.card("example", "API code example", "# API code example\n\n" + code + "\n\n## Other\n\nOther context.")
        self.build()
        hit = self.cli("search", "unique_code_marker")["results"][0]
        self.assertIn("value_0 = 0", hit["text"])
        self.assertIn("value_349 = 349", hit["text"])
        self.assertEqual(hit["text"].count("```"), 2)
        self.assertGreater(hit["line_end"] - hit["line_start"], 350)

    def test_query_target_content_beats_generic_instrument_metadata(self):
        self.source()
        self.card("generic", "锁相放大器 Lock-in Amplifier", "# 锁相放大器\n\n## 概览\n\nThis instrument measures amplitude and phase.",
                  aliases=["锁相放大器", "Lock-in Amplifier"])
        self.card("filter", "Lock-in Amplifier filter configuration", "# Configure filter\n\nSet time constant to control the measurement bandwidth.")
        self.build()
        hits = self.cli("search", "锁相放大器 时间常数")["results"]
        self.assertEqual(hits[0]["document_id"], "filter")
        self.assertNotEqual(hits[0]["line_start"], hits[0]["line_end"])

    def test_translated_query_does_not_penalize_english_technical_evidence(self):
        self.source()
        self.card("overview", "锁相放大器 Lock-in Amplifier", "# 概览\n\n锁相放大器可以检查设置。", aliases=["锁相放大器", "锁相"])
        self.card("details", "Lock-in Amplifier", "# Time constant\n\nThe time constant sets lowpass filtering bandwidth.")
        self.build()
        self.assertEqual(self.cli("search", "锁相放大器 时间常数")["results"][0]["document_id"], "details")

    def test_sweep_query_matches_a_method_identifier_component(self):
        self.source()
        self.card("fra-generic", "Frequency Response Analyzer", "# FRA overview\n\nInstrument reference.")
        self.card("fra-sweep", "Frequency Response Analyzer", "# fra.set_sweep\n\nConfigure frequency points with set_sweep.")
        self.build()
        self.assertEqual(self.cli("search", "FRA 扫频")["results"][0]["document_id"], "fra-sweep")

    def test_version_and_spaced_unit_query_prefers_combined_evidence(self):
        self.source()
        for i in range(5):
            self.card(f"frontend-{i}", "set_frontend", "# 6 GHz mode\n\nAnalog bandwidth configuration.")
        self.card("version", "Version compatibility", "# Changes\n\n4.2.1 added the 6GHz frontend option.")
        self.build()
        self.assertEqual(self.cli("search", "6 GHz 4.2.1")["results"][0]["document_id"], "version")

    def test_shared_example_with_both_api_terms_beats_adjacent_parameter_page(self):
        self.source()
        self.card("logging", "start_logging | Datalogger", "# Parameter: sample_rate\n\nThe sample_rate parameter configures sample rate for logging.")
        self.card("example", "Python examples", "# Streaming example\n\n```python\nfrom moku.instruments import Datalogger\ni.start_streaming(sample_rate=1000)\n```\n")
        self.build()
        self.assertEqual(self.cli("search", "Datalogger start_streaming sample_rate")["results"][0]["document_id"], "example")

    def test_index_tampering_is_rejected_even_with_the_original_corpus_fingerprint(self):
        self.source()
        self.card("original", "Oscilloscope", "# Oscilloscope\n\nOfficial original evidence.")
        self.build()
        path = self.root / "indexes/search-index.json"
        index = json.loads(path.read_text(encoding="utf-8"))
        index["chunks"][0]["text"] = "Invented unsupported technical claim"
        path.write_text(json.dumps(index), encoding="utf-8")
        invalid = self.cli("validate", code=2)
        self.assertIn("index", " ".join(invalid["errors"]).lower())
        self.assertIn("hash", " ".join(invalid["errors"]).lower())

    def test_index_checksum_is_required_and_deterministic(self):
        self.source()
        self.build()
        checksum = self.root / "indexes/search-index.sha256"
        self.assertTrue(checksum.is_file())
        original = checksum.read_bytes()
        self.build()
        self.assertEqual(checksum.read_bytes(), original)
        checksum.unlink()
        self.assertIn("hash", " ".join(self.cli("search", "reference", code=2)["errors"]).lower())

    def test_longer_fence_preserves_nested_fences_and_heading_like_code(self):
        self.source()
        body = "# Code example\n\n````markdown\n```python\n## This is code, not a section\nunique_nested_marker = 42\n```\n````not-a-close\n## Still code\n````\n\n## Actual section\n\nOther content."
        self.card("nested", "Nested fence example", body)
        self.build()
        found = self.cli("search", "unique_nested_marker")["results"][0]
        self.assertIn("## Still code", found["text"])
        self.assertIn("````not-a-close", found["text"])
        self.assertNotIn("## Actual section", found["text"])

    def test_exact_api_method_beats_adjacent_parameter_methods_and_results_are_diverse(self):
        self.source()
        self.card("stream", "start_streaming | Datalogger", "# start_streaming\n\nStart data streaming using sample_rate.\n\n## Method details\n\nstart_streaming parameters.\n\n## More\n\nstart_streaming response.")
        self.card("logging", "start_logging | Datalogger", "# start_logging\n\nThe sample_rate parameter configures the sample rate for logging.")
        self.card("rate", "set_samplerate | Datalogger", "# set_samplerate\n\nThe sample_rate parameter configures sample rate.")
        self.build()
        hits = self.cli("search", "Datalogger start_streaming sample_rate", "--top", "5")["results"]
        self.assertEqual(hits[0]["document_id"], "stream")
        self.assertLessEqual(sum(h["document_id"] == "stream" for h in hits), 2)

    def test_no_result_is_explicit_and_has_no_fabricated_matches(self):
        self.source()
        self.build()
        found = self.cli("search", "unrelatedquasarengine")
        self.assertEqual(found["results"], [])
        self.assertTrue(found["message"])

    def test_unknown_applicability_in_title_does_not_turn_into_model_claim(self):
        self.source(title="Moku:Pro shared API discussion", text="# API\n\nOscilloscope configuration.")
        self.build()
        found = self.cli("search", "oscilloscope", "--model", "Moku:Go")
        self.assertEqual(found["results"][0]["models"], [])
        self.assertEqual(found["results"][0]["model_scope"], "unknown")

    def test_failed_source_records_are_valid_but_not_searchable_evidence(self):
        record = self.source("src-failed", text="# Discarded\n\nfailed-source-should-not-appear")
        record.update(status="error", http_status=404, raw_path=None, text_path=None,
                      sha256_raw=None, sha256_text=None, final_url=None, error="HTTP 404")
        self.flush_manifest()
        self.build()
        self.assertEqual(self.cli("search", "failed-source-should-not-appear")["results"], [])
        self.assertTrue(self.cli("validate")["ok"])

    def test_browser_observation_does_not_require_an_unobserved_http_status(self):
        self.source(source_type="browser_observed_excerpt", http_status=None,
                    observed_scope="selected visible page text; not complete HTML")
        self.build()
        self.assertTrue(self.cli("validate")["ok"])

    def test_failed_attempt_can_have_no_observed_title(self):
        record = self.source()
        record.update(status="error", title=None, http_status=None, raw_path=None, text_path=None,
                      sha256_raw=None, sha256_text=None, final_url=None, error="TLS failed")
        self.flush_manifest()
        self.build()
        self.assertTrue(self.cli("validate")["ok"])

    def test_incomplete_source_contract_is_rejected(self):
        record = self.source()
        del record["http_status"]
        record["status"] = "error"
        record.update(raw_path=None, text_path=None, sha256_raw=None, sha256_text=None, error="Failed")
        self.flush_manifest()
        invalid = self.cli("validate", code=2)
        self.assertIn("http_status", " ".join(invalid["errors"]))

    def test_official_url_in_body_or_alias_cannot_replace_saved_evidence(self):
        self.source()
        url = "https://www.liquidinstruments.com/instruments/oscilloscope/"
        for body, aliases in [("# Oscilloscope\n\nOfficial scope: " + url, []),
                              ("# Oscilloscope\n\nUnarchived summary.", [url])]:
            with self.subTest(body=body):
                self.card("direct", "Oscilloscope", body, source_ids=[], aliases=aliases)
                rejected = self.cli("build", code=2)
                self.assertIn("source_ids", " ".join(rejected["errors"]))

    def test_knowledge_cannot_reference_a_failed_source(self):
        record = self.source()
        record.update(status="error", title=None, http_status=None, raw_path=None, text_path=None,
                      sha256_raw=None, sha256_text=None, final_url=None, error="TLS failed")
        self.flush_manifest()
        self.card("failed", "Unverified summary", "# Unverified\n\nClaim.")
        rejected = self.cli("build", code=2)
        self.assertIn("no successful saved evidence", " ".join(rejected["errors"]))

    def test_integrity_rejection_prevents_indexing_tampered_text(self):
        source = self.source()
        (self.root / source["text_path"]).write_text("tampered", encoding="utf-8")
        rejected = self.cli("build", code=2)
        self.assertIn("hash", " ".join(rejected["errors"]).lower())
        self.assertFalse((self.root / "indexes/search-index.json").exists())

    def test_validator_detects_duplicate_source_id_missing_path_and_external_url(self):
        self.source()
        self.source(url="https://liquidinstruments.com.evil.example/steal", raw_path="sources/raw/missing.txt")
        invalid = self.cli("validate", code=2)
        errors = " ".join(invalid["errors"]).lower()
        self.assertIn("duplicate", errors)
        self.assertIn("missing", errors)
        self.assertIn("official", errors)

    def test_validator_rejects_outside_paths_and_dangling_knowledge_references(self):
        self.source(text_path="../outside.md")
        self.card("dangling", "Missing evidence", "# Missing evidence", source_ids=["does-not-exist"])
        invalid = self.cli("validate", code=2)
        errors = " ".join(invalid["errors"]).lower()
        self.assertIn("outside", errors)
        self.assertIn("does-not-exist", errors)

    def test_malformed_metadata_is_reported_as_validation_error(self):
        self.source()
        path = self.card("broken", "Broken metadata", "# Broken metadata")
        path.write_text('```json\n{"id":"broken","models":"Moku:Go"}\n```\n', encoding="utf-8")
        invalid = self.cli("validate", code=2)
        self.assertIn("metadata", " ".join(invalid["errors"]).lower())

    def test_changed_corpus_is_rejected_until_rebuilt_and_build_is_deterministic(self):
        self.source()
        path = self.card("scope", "Oscilloscope", "# Oscilloscope\n\nOscilloscope sampling.")
        self.build()
        original_index = (self.root / "indexes/search-index.json").read_bytes()
        self.build()
        self.assertEqual((self.root / "indexes/search-index.json").read_bytes(), original_index)
        path.write_text(path.read_text(encoding="utf-8") + "\nA new statement.\n", encoding="utf-8")
        found = self.cli("search", "oscilloscope", code=2)
        self.assertIn("stale", " ".join(found["errors"]).lower())
        self.assertIn("stale", " ".join(self.cli("validate", code=2)["errors"]).lower())
        self.build()
        self.assertTrue(self.cli("validate")["ok"])


if __name__ == "__main__":
    unittest.main()
