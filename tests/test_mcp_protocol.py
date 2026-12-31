"""Real STDIO contract tests; run with .venv-mcp/Scripts/python.exe."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import test_kb


HAS_MCP = importlib.util.find_spec("mcp") is not None
if HAS_MCP:
    from datetime import timedelta
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parents[1] / "tools/mcp_server.py"


@unittest.skipUnless(HAS_MCP, "Run MCP tests using the project's .venv-mcp Python")
class MokuProtocolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fixture = test_kb.KnowledgeBaseTest(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.fixture.source(text="# Official reference\n\nwaveform sample reference.\n")
        self.fixture.card("go-waveform", "Waveform Generator", "# Waveform\n\nwaveform sine fixture evidence.", models=["Moku:Go"])
        self.fixture.card("pro-waveform", "Waveform Generator", "# Waveform\n\nwaveform sine pro evidence.", models=["Moku:Pro"])
        self.fixture.card("shared-waveform", "Waveform API", "# Waveform\n\nwaveform shared method reference.")
        (self.root / "maintenance").mkdir()
        (self.root / "maintenance/coverage.md").write_text("# Coverage\n\nFixture boundary: no hardware tests.\n", encoding="utf-8")
        (self.root / "maintenance/update-procedure.md").write_text("# Update\n\nSave evidence, build and validate.\n", encoding="utf-8")
        self.fixture.build()

    def parameters(self):
        return StdioServerParameters(command=sys.executable,
            args=["-X", "utf8", str(SERVER), "--root", str(self.root)],
            cwd=tempfile.gettempdir(), env={"PYTHONUTF8": "1"})

    def payload(self, result):
        self.assertFalse(result.isError, result.content)
        self.assertIsInstance(result.structuredContent, dict)
        # Older clients consuming only text receive the same structured evidence.
        self.assertEqual(json.loads(result.content[0].text), result.structuredContent)
        return result.structuredContent

    async def test_stdio_catalog_and_calls_preserve_provenance_scope_and_read_only_files(self):
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errlog:
            async with stdio_client(self.parameters(), errlog=errlog) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=20)) as session:
                    init = await session.initialize()
                    self.assertEqual(init.serverInfo.name, "moku-knowledge")
                    tools = (await session.list_tools()).tools
                    self.assertEqual({t.name for t in tools}, {"search_moku", "read_moku_source", "get_moku_coverage"})
                    for tool in tools:
                        self.assertTrue(tool.annotations.readOnlyHint)
                        self.assertFalse(tool.annotations.destructiveHint)
                        self.assertFalse(tool.annotations.openWorldHint)
                    hits = self.payload(await session.call_tool("search_moku", {"query": "waveform", "model": "Go", "top": 10}))
                    documents = {r["document_id"]: r for r in hits["results"]}
                    self.assertIn("go-waveform", documents)
                    self.assertNotIn("pro-waveform", documents)
                    self.assertEqual(documents["shared-waveform"]["model_scope"], "unknown")
                    self.assertIn("applicability_note", documents["shared-waveform"])
                    self.assertEqual(documents["go-waveform"]["source_urls"], ["https://apis.liquidinstruments.com/src-reference"])
                    source = self.payload(await session.call_tool("read_moku_source", {"document": "src-reference", "start_line": 3, "max_lines": 1}))
                    self.assertEqual(source["text"], "waveform sample reference.")
                    self.assertEqual(source["citation"], "sources/text/src-reference.md:3-3")
                    coverage = self.payload(await session.call_tool("get_moku_coverage", {}))
                    self.assertTrue(coverage["ok"])
                    self.assertIn("Fixture boundary", json.dumps(coverage))
        after = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    async def test_protocol_errors_and_same_process_rebuild_are_observable(self):
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errlog:
            async with stdio_client(self.parameters(), errlog=errlog) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=20)) as session:
                    await session.initialize()
                    for arguments in ({"query": ""}, {"query": "waveform", "top": True}, {"query": "waveform", "top": 11}, {"query": "waveform", "model": "invalid"}):
                        self.assertTrue((await session.call_tool("search_moku", arguments)).isError)
                    for document in ("../README.md", "C:/Windows/win.ini", "sources/raw/src-reference.txt", "maintenance/coverage.md"):
                        self.assertTrue((await session.call_tool("read_moku_source", {"document": document})).isError)
                    initial = self.payload(await session.call_tool("search_moku", {"query": "freshuniquemarker"}))
                    self.assertEqual(initial["results"], [])
                    self.fixture.card("new-evidence", "New waveform evidence", "# Newly added\n\nfreshuniquemarker waveform evidence.")
                    stale = await session.call_tool("search_moku", {"query": "freshuniquemarker"})
                    self.assertTrue(stale.isError)
                    self.assertIn("stale", stale.content[0].text.lower())
                    invalid = self.payload(await session.call_tool("get_moku_coverage", {}))
                    self.assertFalse(invalid["ok"])
                    self.fixture.build()
                    refreshed = self.payload(await session.call_tool("search_moku", {"query": "freshuniquemarker"}))
                    self.assertEqual(refreshed["results"][0]["document_id"], "new-evidence")

    async def test_raw_arguments_never_silently_broaden_hardware_filter(self):
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errlog:
            async with stdio_client(self.parameters(), errlog=errlog) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=20)) as session:
                    await session.initialize()
                    for arguments in (
                        {"query": "waveform", "model": "null"},
                        {"query": "waveform", "model": "false"},
                        {"query": "waveform", "model": []},
                        {"query": "waveform", "modle": "Go"},
                        {"query": "waveform", "model": "Go", "extra": 1},
                        {"query": "waveform", "top": "2"},
                    ):
                        with self.subTest(arguments=arguments):
                            self.assertTrue((await session.call_tool("search_moku", arguments)).isError)
                    self.assertTrue((await session.call_tool("get_moku_coverage", {"model": "Go"})).isError)
                    self.assertTrue((await session.call_tool("read_moku_source", {"document": "src-reference", "start_lien": 3})).isError)
                    for model in ("Go", "go", "Moku:Go", "moku_go"):
                        filtered = self.payload(await session.call_tool("search_moku", {"query": "waveform", "model": model}))
                        self.assertEqual(filtered["model_filter"], "Moku:Go")
                        self.assertNotIn("pro-waveform", {r["document_id"] for r in filtered["results"]})
                    unfiltered = self.payload(await session.call_tool("search_moku", {"query": "waveform", "model": None}))
                    self.assertIn("pro-waveform", {r["document_id"] for r in unfiltered["results"]})
                    for tool in (await session.list_tools()).tools:
                        self.assertFalse(tool.inputSchema["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
