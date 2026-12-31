#!/usr/bin/env python3
"""Local, evidence-preserving retrieval for the Moku collection (Python stdlib only)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import unicodedata
from urllib.parse import urlsplit


SCHEMA_VERSION = 3
INDEX_PATH = "indexes/search-index.json"
INDEX_HASH_PATH = "indexes/search-index.sha256"
SOURCE_FIELDS = ("id", "url", "final_url", "title", "source_type", "retrieved_at", "status", "http_status",
                 "raw_path", "text_path", "sha256_raw", "sha256_text")
KNOWN_MODELS = {"Moku:Go", "Moku:Lab", "Moku:Pro", "Moku:Delta"}
MODEL_MARKERS = {"all", "unknown"}
# Search aliases are vocabulary translations, never claims of hardware support.
INSTRUMENTS = {
    "arbitrary_waveform_generator": ("Arbitrary Waveform Generator", "任意波形发生器", "任意波形生成器", "任意波形", "AWG"),
    "waveform_generator": ("Waveform Generator", "波形发生器", "波形生成器", "信号发生器"),
    "frequency_response_analyzer": ("Frequency Response Analyzer", "Frequency Response Analyser", "频率响应分析仪", "频响分析仪", "频响分析", "FRA", "Bode", "波特图"),
    "spectrum_analyzer": ("Spectrum Analyzer", "Spectrum Analyser", "频谱分析仪", "频谱仪"),
    "oscilloscope": ("Oscilloscope", "示波器"),
    "lock_in_amplifier": ("Lock-in Amplifier", "Lock in Amplifier", "Lockin Amplifier", "LIA", "锁相放大器", "锁相放大仪"),
    "pid_controller": ("PID Controller", "PID 控制器", "PID控制器", "PID"),
    "digital_filter_box": ("Digital Filter Box", "数字滤波器", "数字滤波盒", "滤波器盒"),
    "fir_filter_builder": ("FIR Filter Builder", "FIRFilter", "FIR", "FIR滤波器", "FIR 滤波器", "有限冲激响应滤波器"),
    "laser_lock_box": ("Laser Lock Box", "激光锁定盒", "激光锁频", "激光锁定", "激光锁相"),
    "phasemeter": ("Phasemeter", "Phase Meter", "相位计", "相位测量仪"),
    "data_logger": ("Data Logger", "Datalogger", "数据记录器", "数据记录仪", "数据采集记录"),
    "logic_analyzer": ("Logic Analyzer", "Logic Analyser", "Logic Analyzer Pattern Generator", "Logic Analyzer / Pattern Generator", "逻辑分析仪", "逻辑分析器", "码型发生器", "Pattern Generator"),
    "time_frequency_analyzer": ("Time & Frequency Analyzer", "Time and Frequency Analyzer", "Time-Frequency Analyzer", "时间频率分析仪", "时间与频率分析仪", "时频分析仪", "TFA"),
    "neural_network": ("Neural Network", "神经网络", "神经网络仪器"),
    "gigabit_streamer": ("Gigabit Streamer", "千兆流式传输", "千兆数据流", "千兆流器"),
    "multi_instrument_mode": ("Multi-instrument Mode", "Multi Instrument Mode", "多仪器模式", "多仪器", "MiM"),
}
CONCEPTS = {
    "上传": "upload", "下载": "download", "正弦波": "sine", "正弦": "sine", "方波": "square",
    "锯齿波": "ramp", "三角波": "triangle", "波特图": "bode", "扫频": "sweep", "频率": "frequency",
    "增益": "gain", "相位": "phase", "时间常数": "time constant", "触发": "trigger", "采样率": "sample rate",
    "采样": "sampling", "带宽": "bandwidth", "输入": "input", "输出": "output", "通道": "channel",
    "连接": "connect", "部署": "deploy", "保存": "save", "数据": "data", "电压": "voltage",
    "幅度": "amplitude", "偏置": "offset", "滤波": "filter", "延迟": "delay", "反馈": "feedback",
    "解调": "demodulation", "频谱": "spectrum", "噪声": "noise", "饱和": "saturation", "限制": "limit",
    "以太网": "ethernet", "无线": "wifi", "固件": "firmware", "版本": "version", "同步": "synchronization",
    "滤波系数": "filter coefficients", "系数": "coefficients",
}
STOPWORDS = set("a an the of to for on in is are and or with by from how what do does can use using set get moku".split())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_url(value) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower().rstrip(".")
        return parsed.scheme in {"http", "https"} and not parsed.username and not parsed.password and (
            host == "liquidinstruments.com" or host.endswith(".liquidinstruments.com"))
    except ValueError:
        return False


def safe_path(root: Path, value, label: str, errors: list[str]) -> Path | None:
    if not isinstance(value, str) or not value or "\\" in value:
        errors.append(f"{label}: path must be a nonempty relative path using forward slashes")
        return None
    relative = PurePosixPath(value)
    if relative.is_absolute() or ":" in value or ".." in relative.parts:
        errors.append(f"{label}: path points outside collection root: {value}")
        return None
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        errors.append(f"{label}: resolved path points outside collection root: {value}")
        return None
    return path


def valid_date(value) -> bool:
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def model_values(value, label: str, errors: list[str]) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        errors.append(f"{label}: metadata models must be an array of nonempty strings")
        return []
    out = []
    for item in value:
        normalized = normalize_model(item)
        if normalized not in KNOWN_MODELS | MODEL_MARKERS:
            errors.append(f"{label}: unrecognized model metadata {item!r}; use an exact Moku model, all, or unknown")
        else:
            out.append(normalized)
    if "all" in out and any(v in KNOWN_MODELS for v in out):
        errors.append(f"{label}: metadata cannot mix all with explicit models")
    if "unknown" in out and len(out) > 1:
        errors.append(f"{label}: metadata cannot mix unknown with claimed applicability")
    return list(dict.fromkeys(out))


def normalize_model(value: str) -> str:
    compact = re.sub(r"[\s:_-]", "", value).lower()
    for canonical in KNOWN_MODELS:
        if compact == re.sub(r"[\s:_-]", "", canonical).lower():
            return canonical
    return value.lower().strip()


def read_knowledge(path: Path, root: Path, errors: list[str]):
    relative = path.relative_to(root).as_posix()
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        errors.append(f"{relative}: cannot read UTF-8 knowledge: {exc}")
        return None
    first = next((i for i, line in enumerate(lines) if line.strip()), -1)
    if first < 0 or lines[first].strip() != "```json":
        errors.append(f"{relative}: metadata must start with a fenced json object")
        return None
    end = next((i for i in range(first + 1, len(lines)) if lines[i].strip() == "```"), None)
    if end is None:
        errors.append(f"{relative}: metadata JSON fence is not closed")
        return None
    try:
        meta = json.loads("\n".join(lines[first + 1:end]))
    except json.JSONDecodeError as exc:
        errors.append(f"{relative}: malformed metadata JSON: {exc}")
        return None
    if not isinstance(meta, dict):
        errors.append(f"{relative}: metadata must be an object")
        return None
    for key in ("id", "title", "kind", "status", "verified_at", "version_scope"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            errors.append(f"{relative}: metadata {key} must be a nonempty string")
    for key in ("aliases", "source_ids"):
        if not isinstance(meta.get(key), list) or any(not isinstance(v, str) or not v.strip() for v in meta[key]):
            errors.append(f"{relative}: metadata {key} must be an array of nonempty strings")
    if meta.get("source_ids") == []:
        errors.append(f"{relative}: metadata source_ids must contain at least one successfully saved source ID")
    meta["models"] = model_values(meta.get("models"), relative, errors)
    if not valid_date(meta.get("verified_at")):
        errors.append(f"{relative}: metadata verified_at must be ISO8601")
    return {"path": relative, "meta": meta, "lines": lines, "body_start": end + 1}


def collect(root: Path):
    """Validate source/knowledge contracts and return only safe, intact documents."""
    errors, warnings, sources, knowledge, tracked = [], [], {}, [], set()
    manifests = sorted((root / "sources/manifests").glob("*.jsonl"))
    for manifest in manifests:
        tracked.add(manifest)
        try:
            content = manifest.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            errors.append(f"{manifest.relative_to(root)}: cannot read manifest: {exc}")
            continue
        for number, line in enumerate(content.splitlines(), 1):
            if not line.strip():
                continue
            label = f"{manifest.relative_to(root).as_posix()}:{number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{label}: malformed source JSON: {exc}")
                continue
            if not isinstance(record, dict):
                errors.append(f"{label}: source record must be an object")
                continue
            for required in SOURCE_FIELDS:
                if required not in record:
                    errors.append(f"{label}: source metadata is missing required field {required}")
            ident = record.get("id")
            if not isinstance(ident, str) or not ident.strip():
                errors.append(f"{label}: source metadata id must be a nonempty string")
                ident = f"invalid-source-{label}"
            if ident in sources:
                errors.append(f"{label}: duplicate source ID {ident}")
            sources[ident] = record
            for key in ("title", "source_type"):
                if key == "title" and record.get("status") == "error" and record.get(key) in (None, ""):
                    continue
                if not isinstance(record.get(key), str) or not record[key].strip():
                    errors.append(f"{label}: source metadata {key} must be a nonempty string")
            for key in ("url", "final_url"):
                # An unsuccessful HTTP attempt may have no final URL.
                if key == "final_url" and record.get("status") == "error" and record.get(key) is None:
                    continue
                if not official_url(record.get(key)):
                    errors.append(f"{label}: {key} must use the official liquidinstruments.com domain")
            if not valid_date(record.get("retrieved_at")):
                errors.append(f"{label}: retrieved_at must be ISO8601")
            if "models" in record:
                model_values(record["models"], label, errors)
            if "version_scope" in record and (not isinstance(record["version_scope"], str) or not record["version_scope"]):
                errors.append(f"{label}: version_scope metadata must be a nonempty string")
            if record.get("status") not in {"ok", "error"}:
                errors.append(f"{label}: source status must be ok or error")
                continue
            http = record.get("http_status")
            if not (http is None or isinstance(http, int) and not isinstance(http, bool) and 100 <= http <= 599):
                errors.append(f"{label}: malformed http_status")
            if record["status"] == "error":
                for key in ("raw_path", "text_path", "sha256_raw", "sha256_text"):
                    if record.get(key) is not None:
                        errors.append(f"{label}: failed source must have null {key}")
                if not isinstance(record.get("error"), str) or not record["error"].strip():
                    errors.append(f"{label}: failed source needs an error explanation")
                continue
            observed_browser = "browser" in str(record.get("source_type", "")).lower() and "observed" in str(record.get("source_type", "")).lower()
            if not (observed_browser and http is None) and (not isinstance(http, int) or not 200 <= http < 300):
                errors.append(f"{label}: successful source needs a successful HTTP status")
            for kind in ("raw", "text"):
                path = safe_path(root, record.get(f"{kind}_path"), f"{label} {kind}", errors)
                expected_hash = record.get(f"sha256_{kind}")
                if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                    errors.append(f"{label}: malformed sha256_{kind} hash")
                if path is None:
                    continue
                if not path.is_file():
                    errors.append(f"{label}: missing {kind} file {record.get(f'{kind}_path')}")
                    continue
                tracked.add(path)
                try:
                    if digest(path) != expected_hash:
                        errors.append(f"{label}: {kind} hash mismatch for {record[f'{kind}_path']}")
                    if kind == "text" and not path.read_text(encoding="utf-8-sig").strip():
                        errors.append(f"{label}: successful source has empty saved text")
                except (OSError, UnicodeError) as exc:
                    errors.append(f"{label}: cannot read {kind} file: {exc}")
    ids = set()
    for path in sorted((root / "knowledge").rglob("*.md")):
        if path.name.upper() in {"AGENTS.MD", "CLAUDE.MD"}:
            continue
        if not path.resolve().is_relative_to(root):
            errors.append(f"{path}: knowledge path points outside collection root")
            continue
        tracked.add(path)
        doc = read_knowledge(path, root, errors)
        if doc is None:
            continue
        meta = doc["meta"]
        ident = meta.get("id")
        if isinstance(ident, str):
            if ident in ids or ident in sources:
                errors.append(f"{doc['path']}: duplicate knowledge/source ID {ident}")
            ids.add(ident)
        refs = meta.get("source_ids", [])
        if isinstance(refs, list):
            for ref in refs:
                if not isinstance(ref, str):
                    continue
                if ref not in sources:
                    errors.append(f"{doc['path']}: dangling knowledge source ID {ref}")
                elif sources[ref].get("status") != "ok":
                    errors.append(f"{doc['path']}: source ID {ref} has no successful saved evidence")
        knowledge.append(doc)
    if not sources:
        warnings.append("No source records found; official-source coverage is empty.")
    fingerprint = hashlib.sha256()
    for path in sorted(tracked, key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        try:
            fingerprint.update(relative.encode("utf-8") + b"\0" + digest(path).encode("ascii") + b"\n")
        except OSError as exc:
            errors.append(f"{relative}: changed or unreadable during validation: {exc}")
    return {"errors": errors, "warnings": warnings, "sources": sources, "knowledge": knowledge,
            "fingerprint": fingerprint.hexdigest(), "tracked_files": len(tracked)}


def section_chunks(lines: list[str], start: int = 0, limit: int = 4200):
    """Split at headings or paragraph boundaries; fenced code remains one unit."""
    blocks, block_start, fenced, fence_token, heading = [], start, False, "", ""
    current_heading = ""
    for i in range(start, len(lines)):
        stripped = lines[i].lstrip()
        fence = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence:
            token = fence.group(1)
            if not fenced:
                fenced, fence_token = True, token
            elif (token[0] == fence_token[0] and len(token) >= len(fence_token)
                  and not stripped[len(token):].strip()):
                fenced = False
        is_heading = not fenced and not fence and re.match(r"^#{1,6}\s+", stripped)
        if is_heading:
            if i > block_start:
                blocks.append((block_start, i, current_heading))
            block_start = i
            current_heading = re.sub(r"^#{1,6}\s+", "", stripped)
        elif not fenced and not stripped and i >= block_start:
            blocks.append((block_start, i + 1, current_heading))
            block_start = i + 1
    if block_start < len(lines):
        blocks.append((block_start, len(lines), current_heading))
    pending_start, pending_end, heading = None, None, ""
    for block_start, block_end, block_heading in blocks:
        text = "\n".join(lines[block_start:block_end])
        if not text.strip():
            continue
        same_section = block_heading == heading
        if pending_start is not None and (not same_section or len("\n".join(lines[pending_start:block_end])) > limit):
            yield trim_chunk(lines, pending_start, pending_end, heading)
            pending_start = None
        if pending_start is None:
            pending_start, heading = block_start, block_heading
        pending_end = block_end
    if pending_start is not None:
        yield trim_chunk(lines, pending_start, pending_end, heading)


def trim_chunk(lines, start, end, heading):
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return {"text": "\n".join(lines[start:end]), "line_start": start + 1, "line_end": end, "section": heading}


def pdf_page_metadata(lines: list[str], line_start: int, source_type: str) -> dict:
    """Scope an instrument datasheet chunk to its explicitly labeled PDF page."""
    if source_type != "official_instrument_datasheet_pdf":
        return {}
    page_start = None
    for index in range(line_start - 1, -1, -1):
        if re.fullmatch(r"## PDF page \d+ of \d+", lines[index].strip()):
            page_start = index
            break
    if page_start is None:
        return {}
    content = []
    for line in lines[page_start + 1:]:
        if re.fullmatch(r"## PDF page \d+ of \d+", line.strip()):
            break
        if line.strip():
            content.append(line.strip())
        if len(content) == 2:
            break
    if len(content) < 2:
        return {}
    match = re.fullmatch(r"Moku:(Go|Lab|Pro|Delta)\s+Instrument Datasheet", content[0], re.I)
    if not match:
        return {}
    model = "Moku:" + match.group(1).capitalize()
    models = [model]
    return {"title": f"{model} {content[1]} Datasheet", "models": models, "model_scope": scope(models)}


def skip_index_chunk(document: dict, chunk: dict) -> bool:
    return document["evidence_type"] == "curated_knowledge" and chunk["section"].strip() in {"来源", "官方来源"}


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower().replace("–", "-").replace("—", "-")).strip()


def instrument_matches(text: str) -> set[str]:
    value = normalized_text(text)
    matches = []
    for key, aliases in INSTRUMENTS.items():
        for alias in aliases:
            needle = normalized_text(alias)
            expression = re.escape(needle)
            if needle.isascii():
                expression = r"(?<![a-z0-9_])" + expression + r"(?![a-z0-9_])"
            for match in re.finditer(expression, value):
                matches.append((match.start(), match.end(), key))
    # Longest overlap wins: Arbitrary Waveform Generator is distinct from Waveform Generator.
    chosen, occupied = set(), []
    for start, end, key in sorted(matches, key=lambda m: (-(m[1] - m[0]), m[0], m[2])):
        if not any(start < b and end > a for a, b in occupied):
            chosen.add(key)
            occupied.append((start, end))
    return chosen


def tokens(text: str) -> list[str]:
    value = normalized_text(text)
    # Equivalent printed unit forms must match (6 GHz / 6GHz).
    value = re.sub(r"\b(\d+(?:\.\d+)?)\s+(ghz|mhz|khz|hz)\b", r"\1\2", value)
    words = re.findall(r"[a-z0-9]+(?:[_:.\-][a-z0-9]+)*", value)
    # Keep exact API identifiers and expose their words for conceptual queries.
    words += [part for word in words if "_" in word for part in word.split("_")]
    out = [w[:-1] if w.endswith("s") and len(w) > 4 and not w.endswith("ss") else w for w in words if w not in STOPWORDS]
    for run in re.findall(r"[\u3400-\u9fff]+", value):
        out.extend(run[i:i + 2] for i in range(len(run) - 1))
        if len(run) <= 8:
            out.append(run)
    return out


def query_terms(query: str):
    instruments = instrument_matches(query)
    additions = [INSTRUMENTS[key][0] for key in sorted(instruments)]
    additions += [english for chinese, english in CONCEPTS.items() if chinese in query]
    return set(tokens(query + " " + " ".join(additions))), instruments


def scope(models: list[str]) -> str:
    if "all" in models:
        return "all"
    explicit = [m for m in models if m in KNOWN_MODELS]
    return ", ".join(explicit) if explicit else "unknown"


def saved_official_urls(text):
    urls = [url.rstrip(".,);]") for url in re.findall(r"https?://[^\s<>]+", text)]
    return list(dict.fromkeys(url for url in urls if official_url(url)))


def build_index(root, corpus):
    chunks = []
    sources = corpus["sources"]
    documents = []
    for doc in corpus["knowledge"]:
        meta = doc["meta"]
        refs = meta["source_ids"]
        documents.append((doc, {
            "document_id": meta["id"], "title": meta["title"], "kind": meta["kind"], "models": meta["models"],
            "model_scope": scope(meta["models"]), "aliases": meta["aliases"], "source_ids": refs,
            "source_urls": list(dict.fromkeys([sources[ref].get("final_url") or sources[ref]["url"] for ref in refs]
                                               + saved_official_urls("\n".join(doc["lines"][doc["body_start"]:])))),
            "status": meta["status"], "verified_at": meta["verified_at"], "version_scope": meta["version_scope"],
            "path": doc["path"], "evidence_type": "curated_knowledge",
        }))
    for ident, record in sorted(sources.items()):
        if record["status"] != "ok":
            continue
        path = record["text_path"]
        models = [normalize_model(m) for m in record.get("models", [])]
        doc = {"path": path, "body_start": 0, "lines": (root / path).read_text(encoding="utf-8-sig").splitlines()}
        documents.append((doc, {
            "document_id": ident, "title": record["title"], "kind": record["source_type"], "models": models,
            "model_scope": scope(models), "aliases": [], "source_ids": [ident],
            "source_urls": [record.get("final_url") or record["url"]], "status": record["status"],
            "verified_at": record["retrieved_at"], "version_scope": record.get("version_scope", "unknown"),
            "path": path, "evidence_type": "official_source_snapshot",
        }))
    for doc, meta in documents:
        for part, chunk in enumerate(section_chunks(doc["lines"], doc["body_start"]), 1):
            if all(not line.strip() or line.lstrip().startswith("#") for line in chunk["text"].splitlines()):
                continue
            if skip_index_chunk(meta, chunk):
                continue
            page_meta = pdf_page_metadata(doc["lines"], chunk["line_start"], meta["kind"])
            entry = {**meta, **page_meta, **chunk, "chunk_id": f"{meta['document_id']}:{part}"}
            searchable = entry["title"] + " " + " ".join(meta["aliases"]) + " " + chunk["text"]
            entry["terms"] = dict(Counter(tokens(searchable)))
            entry["body_terms"] = sorted(set(tokens(chunk["text"])))
            entry["length"] = sum(entry["terms"].values())
            known = instrument_matches(entry["title"] + " " + " ".join(meta["aliases"]) + " " + chunk["section"])
            # Shared example pages identify their instrument inside the code.
            entry["instruments"] = sorted(known or instrument_matches(chunk["text"]))
            chunks.append(entry)
    frequencies = Counter()
    for chunk in chunks:
        frequencies.update(chunk["terms"].keys())
    return {"schema_version": SCHEMA_VERSION, "corpus_fingerprint": corpus["fingerprint"],
            "documents": len(documents), "chunks": chunks, "document_frequency": dict(sorted(frequencies.items())),
            "average_length": sum(c["length"] for c in chunks) / max(len(chunks), 1)}


def read_index(root, corpus):
    path = root / INDEX_PATH
    if not path.is_file():
        return None, ["Search index is missing; run python tools/kb.py build."]
    try:
        encoded = path.read_bytes()
        expected_hash = (root / INDEX_HASH_PATH).read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{64}", expected_hash) or hashlib.sha256(encoded).hexdigest() != expected_hash:
            return None, ["Search index hash mismatch; rebuild it."]
        index = json.loads(encoded.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, [f"Search index or hash is unreadable: {exc}; rebuild it."]
    if not isinstance(index, dict) or index.get("schema_version") != SCHEMA_VERSION or not isinstance(index.get("chunks"), list):
        return None, ["Search index schema is invalid or obsolete; rebuild it."]
    if index.get("corpus_fingerprint") != corpus["fingerprint"]:
        return None, ["Search index is stale: corpus changed; run python tools/kb.py build."]
    return index, []


def search_index(index, query, model, top):
    terms, instruments = query_terms(query)
    concepts = set(tokens(" ".join(english for chinese, english in CONCEPTS.items() if chinese in query)))
    exact_methods = set(re.findall(r"\b[a-zA-Z][a-zA-Z0-9]*_[a-zA-Z0-9_]+\b", query.lower()))
    candidates, total, avg = [], len(index["chunks"]), index["average_length"] or 1
    for chunk in index["chunks"]:
        claimed = set(chunk["models"]) & KNOWN_MODELS
        if model and claimed and model not in claimed:
            continue
        matching = terms & chunk["terms"].keys()
        if not matching:
            continue
        score = 0.0
        for term in matching:
            count = chunk["terms"][term]
            df = index["document_frequency"][term]
            inverse = math.log(1 + (total - df + 0.5) / (df + 0.5))
            score += inverse * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * chunk["length"] / avg))
        title_terms = set(tokens(chunk["title"] + " " + chunk["section"] + " " + " ".join(chunk["aliases"])))
        score += 0.7 * len(terms & title_terms)
        score += 12 * len(concepts & set(chunk["body_terms"]))
        for method in exact_methods:
            if method in normalized_text(chunk["title"] + " " + chunk["section"]):
                score += 32
            elif method in normalized_text(chunk["text"]):
                score += 24
        known = set(chunk["instruments"])
        if instruments & known:
            score += 22 * len(instruments & known)
        elif instruments and known:
            score *= 0.2
        phrase = normalized_text(query)
        if len(phrase) >= 4 and phrase in normalized_text(chunk["title"] + " " + chunk["text"]):
            score += 9
        if chunk["evidence_type"] == "curated_knowledge":
            score *= 1.08
        if model and model in claimed:
            score *= 1.1
        result = {k: v for k, v in chunk.items() if k not in {"terms", "body_terms", "length", "instruments", "aliases"}}
        result["score"] = round(score, 4)
        result["citation"] = f"{chunk['path']}:{chunk['line_start']}-{chunk['line_end']}"
        result["matched_terms"] = sorted(matching)
        if chunk["model_scope"] == "unknown":
            result["applicability_note"] = "Hardware applicability is unknown; shared API text is not hardware support evidence."
        candidates.append(result)
    candidates.sort(key=lambda r: (-r["score"], r["path"], r["line_start"]))
    counts, diverse = Counter(), []
    for candidate in candidates:
        if counts[candidate["document_id"]] >= 2:
            continue
        counts[candidate["document_id"]] += 1
        diverse.append(candidate)
        if len(diverse) >= top:
            break
    return diverse


def output(payload, as_json):
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    if payload.get("errors"):
        for error in payload["errors"]:
            print(f"ERROR: {error}")
    if "results" in payload:
        print(payload["message"])
        for i, result in enumerate(payload["results"], 1):
            print(f"\n{i}. {result['title']} / {result['section']} [{result['score']}]\n   {result['citation']}")
            print(f"   model={result['model_scope']} status={result['status']} version={result['version_scope']}")
            print("   sources=" + ", ".join(result["source_ids"]))
            for url in result["source_urls"]:
                print("   " + url)
            if result.get("applicability_note"):
                print("   " + result["applicability_note"])
            preview = result["text"]
            if len(preview) > 1800:
                preview = preview[:1800] + "\n[Preview shortened; open the cited lines for the complete chunk.]"
            print(preview)
    elif payload.get("ok"):
        print(payload["message"])
    for warning in payload.get("warnings", []):
        print("WARNING: " + warning)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Collection root (default: parent of tools)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "validate", "search"):
        command = sub.add_parser(name)
        command.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
        if name == "search":
            command.add_argument("query")
            command.add_argument("--model", help="Moku:Go, Moku:Lab, Moku:Pro, or Moku:Delta; unknown/shared docs remain labeled")
            command.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "search" and (args.top < 1 or args.top > 100):
        parser.error("--top must be between 1 and 100")
    model = normalize_model(args.model) if args.command == "search" and args.model else None
    if model and model not in KNOWN_MODELS:
        parser.error("--model must name Moku:Go, Moku:Lab, Moku:Pro, or Moku:Delta")
    corpus = collect(root)
    payload = {"ok": not corpus["errors"], "errors": corpus["errors"], "warnings": corpus["warnings"],
               "sources": len(corpus["sources"]), "knowledge_documents": len(corpus["knowledge"]),
               "tracked_files": corpus["tracked_files"], "corpus_fingerprint": corpus["fingerprint"]}
    if corpus["errors"]:
        output(payload, args.json)
        return 2
    if args.command == "build":
        index = build_index(root, corpus)
        path = root / INDEX_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (json.dumps(index, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        temporary = path.with_suffix(".json.tmp")
        temporary.write_bytes(encoded)
        temporary.replace(path)
        hash_path = root / INDEX_HASH_PATH
        hash_temporary = hash_path.with_suffix(".sha256.tmp")
        hash_temporary.write_bytes((hashlib.sha256(encoded).hexdigest() + "\n").encode("ascii"))
        hash_temporary.replace(hash_path)
        payload.update(documents=index["documents"], chunks=len(index["chunks"]), index=INDEX_PATH,
                       index_hash=INDEX_HASH_PATH,
                       message=f"Built {index['documents']} documents / {len(index['chunks'])} section chunks.")
    else:
        index, errors = read_index(root, corpus)
        payload["errors"].extend(errors)
        payload["ok"] = not errors
        if errors:
            output(payload, args.json)
            return 2
        if args.command == "validate":
            payload.update(message="Source integrity, knowledge references, metadata, and index freshness passed.",
                           documents=index["documents"], chunks=len(index["chunks"]))
        else:
            results = search_index(index, args.query, model, args.top)
            payload.update(query=args.query, model_filter=model, results=results,
                           translated_instruments=sorted(query_terms(args.query)[1]),
                           message=f"Found {len(results)} matching chunks." if results else
                           "No matching evidence. Try the official instrument name or a broader technical term; check the coverage backlog.")
    output(payload, args.json)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
