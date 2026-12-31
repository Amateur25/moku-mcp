"""Validated, read-only access to the local Moku evidence collection.

No server, filesystem mutations, network access or instrument control lives here.
Validation is deliberately per call so a long-running STDIO process sees updates.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path, PurePosixPath

try:  # Support both ``python tools/mcp_server.py`` and package imports.
    from . import kb
except ImportError:
    import kb


# Complete payload budgets count JSON characters with ensure_ascii=False,
# including provenance. Search may return ten excerpts, hence its larger cap.
READ_RESPONSE_LIMIT = 32000
SEARCH_RESPONSE_LIMIT = 96000
SEARCH_TEXT_LIMIT = 6000
MAINTENANCE_TEXT_LIMIT = 10000
SEARCH_TEXT_NOTE = "Search excerpt shortened; read the cited document lines for complete evidence."
APPLICABILITY_UNKNOWN = "Hardware applicability is unknown; shared API text is not hardware support evidence."
DOCUMENT_FIELDS = (
    "document_id", "title", "kind", "models", "model_scope", "aliases", "source_ids",
    "source_urls", "status", "verified_at", "version_scope", "path", "evidence_type",
)


def _integer(value, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
    return value


def _text(value, name: str, maximum: int = 1000) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{name} must be nonempty text of at most {maximum} characters.")
    return value


def _serialized_size(payload: dict) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


class MokuKnowledgeBase:
    """Read validated indexed evidence, without caching or rebuilding the index."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def _safe_file(self, relative: str) -> Path:
        errors = []
        path = kb.safe_path(self.root, relative, "MCP file", errors)
        if errors or path is None:
            raise ValueError("; ".join(errors))
        return path

    def _preflight(self) -> list[str]:
        """Reject directory/file links that would make collection read outside root."""
        errors = []
        for relative in ("sources/manifests", "knowledge"):
            try:
                self._safe_file(relative)
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        if errors:
            return errors
        for directory, pattern in (("sources/manifests", "*.jsonl"), ("knowledge", "**/*.md")):
            for path in (self.root / directory).glob(pattern):
                try:
                    self._safe_file(path.relative_to(self.root).as_posix())
                except (OSError, ValueError) as exc:
                    errors.append(str(exc))
        return errors

    def _collect(self) -> dict:
        preflight = self._preflight()
        if preflight:
            return {"errors": preflight, "warnings": [], "sources": {}, "knowledge": [],
                    "fingerprint": None, "tracked_files": 0}
        try:
            corpus = kb.collect(self.root)
            for record in corpus["sources"].values():
                if record.get("status") == "ok":
                    relative = record.get("text_path")
                    if not isinstance(relative, str) or not relative.startswith("sources/text/"):
                        corpus["errors"].append(f"Source text path is outside sources/text evidence scope: {relative}")
            return corpus
        except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
            return {"errors": [f"Cannot validate collection: {exc}"], "warnings": [],
                    "sources": {}, "knowledge": [], "fingerprint": None, "tracked_files": 0}

    def _documents(self, corpus: dict) -> dict:
        """Derive allowed paths and provenance from the current validated corpus."""
        documents = {}
        sources = corpus["sources"]
        for doc in corpus["knowledge"]:
            meta = doc["meta"]
            relative = doc["path"]
            if not relative.startswith("knowledge/") or not relative.endswith(".md"):
                raise ValueError(f"Knowledge path is outside the indexed evidence scope: {relative}")
            refs = meta["source_ids"]
            documents[meta["id"]] = {
                "document_id": meta["id"], "title": meta["title"], "kind": meta["kind"],
                "models": meta["models"], "model_scope": kb.scope(meta["models"]), "aliases": meta["aliases"],
                "source_ids": refs,
                "source_urls": list(dict.fromkeys(
                    [sources[ref].get("final_url") or sources[ref]["url"] for ref in refs]
                    + kb.saved_official_urls("\n".join(doc["lines"][doc["body_start"]:])))),
                "status": meta["status"], "verified_at": meta["verified_at"],
                "version_scope": meta["version_scope"], "path": relative,
                "evidence_type": "curated_knowledge", "lines": doc["lines"], "body_start": doc["body_start"],
            }
        for ident, record in sources.items():
            if record["status"] != "ok":
                continue
            relative = record["text_path"]
            if not relative.startswith("sources/text/"):
                raise ValueError(f"Source text path is outside sources/text evidence scope: {relative}")
            path = self._safe_file(relative)
            models = [kb.normalize_model(model) for model in record.get("models", [])]
            documents[ident] = {
                "document_id": ident, "title": record["title"], "kind": record["source_type"],
                "models": models, "model_scope": kb.scope(models), "aliases": [], "source_ids": [ident],
                "source_urls": [record.get("final_url") or record["url"]], "status": record["status"],
                "verified_at": record["retrieved_at"], "version_scope": record.get("version_scope", "unknown"),
                "path": relative, "evidence_type": "official_source_snapshot",
                "lines": path.read_text(encoding="utf-8-sig").splitlines(), "body_start": 0,
            }
        return documents

    def _validated_index(self, corpus: dict) -> tuple[dict | None, dict, list[str]]:
        try:
            self._safe_file(kb.INDEX_PATH)
            self._safe_file(kb.INDEX_HASH_PATH)
        except (OSError, ValueError) as exc:
            return None, {}, [f"Search index cannot be safely read: {exc}; restore the local index and run python tools/kb.py build."]
        index, errors = kb.read_index(self.root, corpus)
        if errors:
            return None, {}, errors
        try:
            documents = self._documents(corpus)
            if type(index.get("documents")) is not int or index["documents"] != len(documents):
                raise ValueError("document count does not match the current corpus")
            expected = {}
            for ident, document in documents.items():
                for part, chunk in enumerate(kb.section_chunks(document["lines"], document["body_start"]), 1):
                    if all(not line.strip() or line.lstrip().startswith("#") for line in chunk["text"].splitlines()):
                        continue
                    if kb.skip_index_chunk(document, chunk):
                        continue
                    chunk["chunk_id"] = f"{ident}:{part}"
                    expected[(ident, chunk["line_start"], chunk["line_end"])] = chunk
            observed = set()
            chunk_ids = set()
            frequencies = Counter()
            for chunk in index["chunks"]:
                if not isinstance(chunk, dict):
                    raise ValueError("chunk must be an object")
                ident = chunk.get("document_id")
                if not isinstance(ident, str) or ident not in documents:
                    raise ValueError("chunk references an unknown document")
                document = documents[ident]
                start, end = chunk.get("line_start"), chunk.get("line_end")
                if type(start) is not int or type(end) is not int:
                    raise ValueError("chunk citation line numbers must be integers")
                key = (ident, start, end)
                if key in observed or key not in expected:
                    raise ValueError(f"chunk {ident!r} has an invalid or duplicated citation")
                observed.add(key)
                page_meta = kb.pdf_page_metadata(document["lines"], start, document["kind"])
                expected_meta = {**document, **page_meta}
                for field in DOCUMENT_FIELDS:
                    if chunk.get(field) != expected_meta[field]:
                        raise ValueError(f"chunk {ident!r} has inconsistent {field} provenance")
                for field in ("text", "section", "chunk_id"):
                    if chunk.get(field) != expected[key][field]:
                        raise ValueError(f"chunk {ident!r} {field} does not match the cited source lines")
                chunk_id = chunk.get("chunk_id")
                if not isinstance(chunk_id, str) or not chunk_id.startswith(ident + ":") or chunk_id in chunk_ids:
                    raise ValueError("invalid or duplicate chunk ID")
                chunk_ids.add(chunk_id)
                terms = chunk.get("terms")
                if not isinstance(terms, dict) or any(
                    not isinstance(term, str) or not term or type(count) is not int or count < 1
                    for term, count in terms.items()
                ):
                    raise ValueError("invalid search term counts")
                searchable = expected_meta["title"] + " " + " ".join(document["aliases"]) + " " + chunk["text"]
                if terms != dict(Counter(kb.tokens(searchable))):
                    raise ValueError("search terms are not derived from the current cited evidence")
                if type(chunk.get("length")) is not int or chunk["length"] != sum(terms.values()):
                    raise ValueError("invalid search chunk length")
                for field in ("body_terms", "instruments"):
                    if not isinstance(chunk.get(field), list) or any(not isinstance(item, str) for item in chunk[field]):
                        raise ValueError(f"invalid chunk {field}")
                if chunk["body_terms"] != sorted(set(kb.tokens(chunk["text"]))):
                    raise ValueError("body_terms are not derived from the current cited evidence")
                known = kb.instrument_matches(expected_meta["title"] + " " + " ".join(document["aliases"])
                                              + " " + chunk["section"])
                if chunk["instruments"] != sorted(known or kb.instrument_matches(chunk["text"])):
                    raise ValueError("instruments are not derived from the current cited evidence")
                frequencies.update(terms.keys())
            if observed != expected.keys():
                raise ValueError("index is missing current evidence chunks")
            if index.get("document_frequency") != dict(frequencies):
                raise ValueError("invalid search document frequencies")
            average = index.get("average_length")
            if isinstance(average, bool) or not isinstance(average, (int, float)) or not math.isfinite(average):
                raise ValueError("invalid average search length")
            expected_average = sum(chunk["length"] for chunk in index["chunks"]) / max(len(index["chunks"]), 1)
            if average != expected_average:
                raise ValueError("average search length does not match chunks")
            return index, documents, []
        except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
            return None, {}, [f"Search index is corrupt or outside evidence scope: {exc}; run python tools/kb.py build after fixing source validation errors."]

    def _snapshot(self) -> tuple[dict, dict, dict]:
        corpus = self._collect()
        if corpus["errors"]:
            raise ValueError("Collection validation failed: " + "; ".join(corpus["errors"])
                             + ". Fix the collection, then run python tools/kb.py build and validate.")
        index, documents, errors = self._validated_index(corpus)
        if errors:
            raise ValueError("; ".join(errors))
        return corpus, index, documents

    @staticmethod
    def _summary(corpus: dict) -> dict:
        return {"ok": True, "errors": [], "warnings": list(corpus["warnings"]),
                "successful_sources": sum(record["status"] == "ok" for record in corpus["sources"].values()),
                "failed_sources": sum(record["status"] == "error" for record in corpus["sources"].values()),
                "knowledge_documents": len(corpus["knowledge"]), "tracked_files": corpus["tracked_files"],
                "corpus_fingerprint": corpus["fingerprint"]}

    def search(self, query: str, model: str | None = None, top: int = 5) -> dict:
        """Search evidence with current integrity, provenance and scope checks."""
        _text(query, "query")
        _integer(top, "top", 1, 10)
        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model must name Moku:Go, Moku:Lab, Moku:Pro, or Moku:Delta.")
            bare_models = {name.split(":")[1].lower(): name for name in kb.KNOWN_MODELS}
            model = bare_models.get(model.strip().lower(), kb.normalize_model(model))
            if model not in kb.KNOWN_MODELS:
                raise ValueError("model must name Moku:Go, Moku:Lab, Moku:Pro, or Moku:Delta.")
        corpus, index, _ = self._snapshot()
        results = kb.search_index(index, query, model, top)
        for result in results:
            full_text = result["text"]
            result["text"] = full_text[:SEARCH_TEXT_LIMIT]
            result["text_truncated"] = len(full_text) > SEARCH_TEXT_LIMIT
            if result["text_truncated"]:
                result["text_note"] = SEARCH_TEXT_NOTE
        payload = {**self._summary(corpus), "query": query, "model_filter": model, "results": results,
                   "translated_instruments": sorted(kb.query_terms(query)[1]),
                   "message": f"Found {len(results)} matching chunks." if results else
                   "No matching evidence. Try the official instrument name or a broader technical term; check the coverage backlog."}
        if _serialized_size(payload) > SEARCH_RESPONSE_LIMIT:
            minimum = {**payload, "results": [
                {**result, "text": "", "text_truncated": True, "text_note": SEARCH_TEXT_NOTE}
                for result in results
            ]}
            if _serialized_size(minimum) > SEARCH_RESPONSE_LIMIT:
                raise ValueError(f"Search response metadata and required provenance exceed the {SEARCH_RESPONSE_LIMIT}-character response limit; reduce top or narrow the query. Provenance was not dropped.")
            while _serialized_size(payload) > SEARCH_RESPONSE_LIMIT:
                result = max(results, key=lambda entry: len(entry["text"]))
                result["text"] = result["text"][:len(result["text"]) // 2]
                result["text_truncated"] = True
                result["text_note"] = SEARCH_TEXT_NOTE
        return payload

    def read_source(self, document: str, start_line: int = 1, max_lines: int = 100) -> dict:
        """Read exact complete lines from a validated indexed document ID/path."""
        _text(document, "document")
        if ("\\" in document or ":" in document or PurePosixPath(document).is_absolute()
                or any(part in {".", ".."} for part in document.split("/"))):
            raise ValueError("document must be an exact indexed ID or a safe relative path using forward slashes.")
        _integer(start_line, "start_line", 1, 2**63 - 1)
        _integer(max_lines, "max_lines", 1, 200)
        corpus, index, documents = self._snapshot()
        indexed_ids = {chunk["document_id"] for chunk in index["chunks"]}
        matches = [entry for ident, entry in documents.items() if ident in indexed_ids
                   and (ident == document or entry["path"] == document)]
        if len(matches) != 1:
            raise ValueError("document is not a unique validated indexed evidence ID/path; search_moku first.")
        entry = matches[0]
        path = self._safe_file(entry["path"])
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Cannot read cited evidence: {exc}; validate and rebuild the collection.") from exc
        if lines != entry["lines"]:
            raise ValueError("Evidence changed during this call; validate and rebuild the collection, then retry.")
        if start_line > len(lines):
            raise ValueError(f"start_line exceeds document total_lines ({len(lines)}).")
        metadata = {key: entry[key] for key in DOCUMENT_FIELDS if key != "aliases"}
        metadata.update(ok=True, corpus_fingerprint=corpus["fingerprint"], total_lines=len(lines),
                        line_start=start_line, text_truncated=False)
        if entry["model_scope"] == "unknown":
            metadata["applicability_note"] = APPLICABILITY_UNKNOWN
        accepted = None
        for end in range(start_line, min(len(lines), start_line + max_lines - 1) + 1):
            candidate = {**metadata, "line_end": end, "next_line": end + 1 if end < len(lines) else None,
                         "citation": f"{entry['path']}:{start_line}-{end}",
                         "text": "\n".join(lines[start_line - 1:end])}
            if _serialized_size(candidate) > READ_RESPONSE_LIMIT:
                if accepted is None:
                    raise ValueError(f"A single line ({start_line}) plus required provenance exceeds the {READ_RESPONSE_LIMIT}-character response limit; the line was not skipped.")
                break
            accepted = candidate
        return accepted

    def _maintenance(self, relative: str, warnings: list[str]) -> dict:
        result = {"path": relative, "text": "", "text_truncated": False}
        try:
            path = self._safe_file(relative)
            with path.open(encoding="utf-8-sig") as source:
                text = source.read(MAINTENANCE_TEXT_LIMIT + 1)
            result.update(text=text[:MAINTENANCE_TEXT_LIMIT], text_truncated=len(text) > MAINTENANCE_TEXT_LIMIT)
        except (OSError, UnicodeError, ValueError) as exc:
            warnings.append(f"Cannot safely read maintenance guide {relative}: {exc}")
        return result

    def coverage(self) -> dict:
        """Return diagnostics even when search/read must refuse a broken index."""
        corpus = self._collect()
        errors = list(corpus["errors"])
        warnings = list(corpus["warnings"])
        index = None
        if not errors:
            index, _, index_errors = self._validated_index(corpus)
            errors.extend(index_errors)
        valid_corpus = not corpus["errors"]
        result = {
            "ok": not errors, "errors": errors, "warnings": warnings,
            "successful_sources": sum(record["status"] == "ok" for record in corpus["sources"].values()) if valid_corpus else None,
            "failed_sources": sum(record["status"] == "error" for record in corpus["sources"].values()) if valid_corpus else None,
            "knowledge_documents": len(corpus["knowledge"]) if valid_corpus else None,
            "documents": index["documents"] if index is not None else None,
            "chunks": len(index["chunks"]) if index is not None else None,
            "tracked_files": corpus["tracked_files"], "corpus_fingerprint": corpus["fingerprint"],
            "maintenance": {
                "coverage": self._maintenance("maintenance/coverage.md", warnings),
                "update_procedure": self._maintenance("maintenance/update-procedure.md", warnings),
            },
        }
        # Corrupt libraries may generate arbitrarily many diagnostics. Bound these
        # explicitly while retaining counts so omitted issues are never hidden.
        for field in ("errors", "warnings"):
            original = result[field]
            result[field + "_count"] = len(original)
            result[field] = [str(item)[:1000] for item in original[:20]]
            result[field + "_truncated"] = len(original) > 20 or any(len(str(item)) > 1000 for item in original[:20])
        while _serialized_size(result) > READ_RESPONSE_LIMIT:
            field = max(("errors", "warnings"), key=lambda key: sum(len(item) for item in result[key]))
            if result[field]:
                result[field].pop()
                result[field + "_truncated"] = True
                continue
            # JSON escaping of unusual maintenance text also counts toward budget.
            guide = max(result["maintenance"].values(), key=lambda entry: len(entry["text"]))
            guide["text"] = guide["text"][:len(guide["text"]) // 2]
            guide["text_truncated"] = True
        return result
