"""HTTP transport and concurrent-call regressions using the installed MCP SDK."""
import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import test_kb

HAS_MCP = importlib.util.find_spec("mcp") is not None
TOOLS = Path(__file__).resolve().parents[1] / "tools"
if HAS_MCP:
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    sys.path.insert(0, str(TOOLS))
    from mcp_server import create_server


@unittest.skipUnless(HAS_MCP, "Run MCP tests using the project's .venv-mcp Python")
class MokuHTTPTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fixture = test_kb.KnowledgeBaseTest(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.fixture.source(text="# Official reference\n\nwaveform sample reference.\n")
        self.fixture.card("go-waveform", "Waveform Generator", "# Waveform\n\nwaveform sine evidence.", models=["Moku:Go"])
        self.fixture.card("pro-waveform", "Waveform Generator", "# Waveform\n\nwaveform pro evidence.", models=["Moku:Pro"])
        (self.root / "maintenance").mkdir()
        (self.root / "maintenance/coverage.md").write_text("# Fixture coverage\n", encoding="utf-8")
        (self.root / "maintenance/update-procedure.md").write_text("# Fixture updates\n", encoding="utf-8")
        self.fixture.build()

    @asynccontextmanager
    async def running_server(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as log:
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-X", "utf8", str(TOOLS / "mcp_server.py"),
                "--root", str(self.root), "--transport", "streamable-http",
                "--host", "127.0.0.1", "--port", str(port),
                cwd=tempfile.gettempdir(), stdout=log, stderr=log,
            )
            try:
                deadline = asyncio.get_running_loop().time() + 15
                while True:
                    if process.returncode is not None:
                        log.seek(0)
                        self.fail("HTTP server exited before accepting connections. " + log.read())
                    try:
                        reader, writer = await asyncio.open_connection("127.0.0.1", port)
                        writer.close()
                        await writer.wait_closed()
                        break
                    except OSError:
                        if asyncio.get_running_loop().time() >= deadline:
                            self.fail("HTTP server did not start within 15 seconds.")
                        await asyncio.sleep(0.05)
                yield f"http://127.0.0.1:{port}/mcp"
            finally:
                if process.returncode is None:
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=10)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()

    @asynccontextmanager
    async def session(self, url):
        async with httpx.AsyncClient(trust_env=False, timeout=20) as client:
            async with streamable_http_client(url, http_client=client) as (read, write, _):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=20)) as session:
                    init = await session.initialize()
                    self.assertEqual(init.serverInfo.name, "moku-knowledge")
                    yield session

    def payload(self, result):
        self.assertFalse(result.isError, result.content)
        self.assertEqual(json.loads(result.content[0].text), result.structuredContent)
        return result.structuredContent

    async def test_http_cli_catalog_evidence_and_strict_arguments(self):
        before = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        async with self.running_server() as url:
            async with self.session(url) as session:
                tools = (await session.list_tools()).tools
                self.assertEqual({tool.name for tool in tools}, {"get_moku_coverage", "search_moku", "read_moku_source"})
                self.assertTrue(all(tool.annotations.readOnlyHint for tool in tools))
                self.assertTrue(all(tool.inputSchema["additionalProperties"] is False for tool in tools))
                self.assertTrue(self.payload(await session.call_tool("get_moku_coverage", {}))["ok"])
                hits = self.payload(await session.call_tool("search_moku", {"query": "waveform", "model": "Go"}))
                documents = {hit["document_id"] for hit in hits["results"]}
                self.assertIn("go-waveform", documents)
                self.assertNotIn("pro-waveform", documents)
                evidence = self.payload(await session.call_tool("read_moku_source", {"document": "src-reference", "start_line": 3, "max_lines": 1}))
                self.assertEqual(evidence["text"], "waveform sample reference.")
                self.assertEqual(evidence["citation"], "sources/text/src-reference.md:3-3")
                self.assertTrue((await session.call_tool("search_moku", {"query": "waveform", "top": "2"})).isError)
                self.assertTrue((await session.call_tool("read_moku_source", {"document": "../private"})).isError)
        after = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)

    async def test_http_rejects_unlisted_host_and_browser_origin(self):
        async with self.running_server() as url:
            async with httpx.AsyncClient(trust_env=False) as client:
                response = await client.get(url, headers={"Host": "untrusted.example:8765"})
                self.assertEqual(response.status_code, 421)
                response = await client.get(url, headers={"Origin": "https://untrusted.example"})
                self.assertEqual(response.status_code, 403)

    async def test_two_independent_http_clients_can_query(self):
        async with self.running_server() as url:
            async with self.session(url) as first, self.session(url) as second:
                results = await asyncio.gather(
                    first.call_tool("search_moku", {"query": "waveform", "model": "Go"}),
                    second.call_tool("get_moku_coverage", {}),
                )
                self.assertTrue(self.payload(results[0])["results"])
                self.assertTrue(self.payload(results[1])["ok"])

    async def test_evidence_validation_does_not_block_other_clients(self):
        started = threading.Event()
        release = threading.Event()

        def slow_coverage():
            started.set()
            release.wait(timeout=2)
            return {"ok": True}

        with patch("mcp_server.MokuKnowledgeBase.coverage", side_effect=slow_coverage):
            server = create_server(self.root)
            request = asyncio.create_task(server.call_tool("get_moku_coverage", {}))
            try:
                deadline = asyncio.get_running_loop().time() + 1
                while not started.is_set() and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)
                self.assertTrue(started.is_set())
                self.assertFalse(request.done(), "Evidence validation blocked the event loop until completion.")
                self.assertEqual(len(await server.list_tools()), 3)
            finally:
                release.set()
                await request


if __name__ == "__main__":
    unittest.main()
