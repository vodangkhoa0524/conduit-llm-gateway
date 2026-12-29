"""H3 (21/12): đánh giá RAG qua ĐÚNG API backend, mỗi bộ dữ liệu độc lập, cấu hình R0-R5.

Với mỗi (bộ, cấu hình): kiểm agent và kho đã nạp đúng cách cắt -> đặt cấu hình truy hồi thuần, gọi retrieval-test cho
mọi câu (truy hồi TRƯỚC cổng) -> đặt cấu hình thật, gọi retrieval-test (đoạn SAU cổng, lưu trước khi ChatService ẩn
nguồn lúc từ chối) -> mỗi câu một hội thoại mới, gửi qua chat thật.

Chế độ:
  count    không mạng: đếm lời gọi và trần chi phí
  mock     chạy toàn bộ luồng với backend giả (kiểm logic, KHÔNG phải kết quả)
  offline  không mạng: tính lại bảng từ raw.jsonl của một lần chạy trước (--out)
  real     gọi backend thật; bắt buộc --confirm-cost, --max-calls, --max-usd (chỉ sau khi Hùng duyệt)

Manifest (JSON):
  {"api": "http://localhost:8081/api", "model": "gpt-4o-mini",
   "datasets": {"qasper": {"data": ["data/prepared-83/qasper"],
                            "files": {"<tên file đã nạp>": "<doc_id>"},
                            "agents": {"R0": "<uuid>", "R1": "<uuid>", "R3": "<uuid>"}}},
   "rag_config": {"R2": {...}, "R3": {...}, "R4": {...}, "R5": {"qasper": {...}}}}
Bỏ "files" thì tên file phải là doc_id + đuôi. Tài khoản lấy từ biến môi trường RAG_EVAL_CREATOR_EMAIL/_PASSWORD
(chủ agent) và RAG_EVAL_BUYER_EMAIL/_PASSWORD (đã mua agent, đủ credit). Không ghi mật khẩu vào file.

"question_mode": "title+question" (chỉ Qasper, khai trong từng bộ hoặc --question-mode): ghép tên bài (dòng "# ..."
đầu tài liệu) vào câu hỏi; tìm trên TOÀN kho, không lọc theo mã bài. Tên bài là đầu vào được biết thêm.
R5 có thể khai ngắn: {"chunk_size": 300|500|1000, "disable": [...], "enable": [...]}; khi đó không đặt max_distance
(backend dùng ngưỡng theo cỡ đoạn).

Phân tích phụ (rag_secondary.py) ghi vào per_question.csv, secondary.csv; chấm LLM ở rag_judge.py.
R2-R4 cần tùy chọn BM25 và metadata của K2 (backend CHƯA có): mode real từ chối chạy khi manifest chưa khai
rag_config tương ứng. R5 chọn trên dev rồi khai trong manifest.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

import numpy as np

import eval_rag_e2e as e
import rag_secondary
import rag_stats
from eval_chunking import chunk
from eval_chunking_size import budget_recall

CONTEXT_CHARS, THRESHOLD = 5000, 0.67
MAX_QUESTION_CHARS = 2000        # RetrievalTestRequest.MAX_QUESTION_CHARS
MAX_CONSECUTIVE_ERRORS = 3
R5_SIZES = (300, 500, 1000)
DEFAULT_API = "http://localhost:8081/api"    # application.yml: port 8081, context-path /api
PENDING_NOTE = "chờ K2 (backend chưa có tùy chọn này)"
BACKEND = e.HERE.parents[1] / "backend-gateway/src/main/java/com/conduit/backendgateway"
REPO = e.HERE.parents[1]
# Khóa cache K3 (27/12) chỉ băm 3 file này. Giữ hàm legacy_version() để đọc lại cache cũ, không dùng cho lượt mới.
LEGACY_VERSIONED = ["rag/ReferenceContext.java", "rag/AnswerContract.java", "service/RagPipeline.java"]
# Mọi thứ quyết định đoạn nào được lấy, xếp hạng, đóng gói và khung gửi mô hình.
VERSIONED = [f"backend-gateway/src/main/java/com/conduit/backendgateway/{f}" for f in (
    "rag/ReferenceContext.java", "rag/AnswerContract.java", "rag/PipelineState.java", "rag/RrfFusion.java",
    "rag/StructuredRetrieval.java", "rag/DocumentScope.java", "domain/rag/RagConfigOptions.java",
    "service/RagPipeline.java", "service/KnowledgeRetrievalService.java", "service/GraphRetrievalService.java",
    "service/AgentRagConfigService.java", "repository/KnowledgeBaseRepository.java")] + [
    "backend-gateway/src/main/resources/application.yml",
    "backend-gateway/src/main/resources/db/migration/V5__add_kb_chunks_hnsw_index.sql",
    "backend-gateway/src/main/resources/db/migration/V16__add_kb_chunks_bm25.sql",
    "backend-gateway/src/main/resources/db/migration/V17__add_kb_chunks_metadata.sql",
    "ai-service/chunking.py", "ai-service/chunk_context.py", "ai-service/ingest.py"]
# Biến môi trường ghi đè application.yml (tên khai cứng: không bao giờ băm RAG_EVAL_*_PASSWORD).
VERSIONED_ENV = ("RAG_TOP_K", "RAG_HARDENED_CONTEXT", "RAG_RELEVANCE_GATE_ONLY", "RAG_RELEVANCE_MAX_DISTANCE")

# Cách cắt và cấu hình của từng mã (tasks.md mục 3). needs != None: cần tính năng của Khoa.
CONFIGS = {
    "R0": {"method": "fixed", "params": {"chunk_size": 1000, "overlap": 0}, "needs": None},
    "R1": {"method": "structure", "params": {"chunk_size": 500, "overlap": 0, "min_size": 200}, "needs": None},
    "R2": {"method": "structure", "params": {"chunk_size": 500, "overlap": 0, "min_size": 200}, "needs": "bm25"},
    "R3": {"method": "structure", "params": {"chunk_size": 500, "overlap": 0, "min_size": 200}, "needs": "metadata"},
    "R4": {"method": "structure", "params": {"chunk_size": 500, "overlap": 0, "min_size": 200}, "needs": "bm25+metadata"},
    "R5": {"method": None, "params": None, "needs": "chọn trên dev"},
}
# Mã đánh giá đầu-cuối trên dev (dev-e2e-dang-ky.md): cấu hình lấy từ manifest (k3_index), chỉ chạy khi nêu ở --configs.
CONFIGS |= {code: {"method": None, "params": None, "needs": "manifest", "extra": True}
            for code in ("R3S", "R3SL", "R3L", "R4L")}
DEFAULT_CODES = [code for code, spec in CONFIGS.items() if not spec.get("extra")]
MAIN_TESTS = [("R2", "R1", "ctx_recall"), ("R4", "R2", "ctx_recall"), ("R5", "R1", "answer_recall")]


class ApiError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message[:300]}")
        self.status = status


class Stop(RuntimeError):
    """Điều kiện dừng (trần lượt, trần tiền, lỗi liên tiếp, sai kho). Phần đã lưu được giữ."""


def default_rag_config(code: str) -> dict:
    c = CONFIGS[code]
    return {"kb_type": "vector", "chunking": {"method": c["method"], "params": c["params"]}, "top_k": 5,
            "pipeline": [
                {"step": "detect_language", "enabled": False},
                {"step": "rewrite_query", "enabled": False},
                {"step": "recall_memory", "enabled": False},
                {"step": "retrieve", "enabled": True, "params": {"context_chars": CONTEXT_CHARS}},
                {"step": "filter_relevance", "enabled": True, "params": {"max_distance": THRESHOLD, "gate_only": True}},
                {"step": "build_context", "enabled": True},
                {"step": "web_search", "enabled": True},
                {"step": "call_llm", "enabled": True}]}


def rag_config_for(manifest: dict, dataset: str, code: str) -> dict | None:
    """None = chưa chạy được (thiếu tính năng hoặc chưa chọn R5)."""
    override = manifest.get("rag_config", {}).get(code)
    if code == "R5" and override:
        override = override.get(dataset)
    if override and code == "R5" and "pipeline" not in override:
        return r5_config(override)
    if override:
        return override
    return default_rag_config(code) if CONFIGS[code]["needs"] is None else None


def r5_config(choice: dict) -> dict:
    """Dạng khai ngắn của R5: cỡ đoạn chọn trên dev và các bước bật/tắt; ngưỡng cổng để backend tự chọn theo cỡ."""
    unknown = set(choice) - {"chunk_size", "enable", "disable"}
    if unknown or choice.get("chunk_size") not in R5_SIZES:
        raise Stop(f"R5 khai sai: chunk_size phải thuộc {R5_SIZES}, khóa lạ: {sorted(unknown)}")
    config = default_rag_config("R1")
    config["chunking"]["params"] = {"chunk_size": choice["chunk_size"], "overlap": 0, "min_size": 200}
    disable = set(choice.get("disable", []))
    if "filter_relevance" in disable:
        disable.add("web_search")    # luật backend: web_search cần filter_relevance
    for step in config["pipeline"]:
        if step["step"] == "filter_relevance":
            step["params"] = {"gate_only": True}
        if step["step"] in choice.get("enable", []):
            step["enabled"] = True
        if step["step"] in disable:
            step["enabled"] = False
    return config


def enabled(config: dict, name: str) -> dict | None:
    """Bước đang bật (trả cả params), None nếu tắt."""
    return next((s for s in config["pipeline"] if s["step"] == name and s["enabled"]), None)


def pure_retrieval(config: dict) -> dict:
    """Cùng kho và ngân sách nhưng tắt mọi bước lọc hoặc gọi LLM (web_search phải tắt theo filter_relevance)."""
    out = copy.deepcopy(config)
    for step in out["pipeline"]:
        if step["step"] in ("rewrite_query", "recall_memory", "filter_relevance", "web_search"):
            step["enabled"] = False
    return out


def check_config(config: dict) -> None:
    for step in config["pipeline"]:
        if step["step"] == "recall_memory" and step["enabled"]:
            raise Stop("Cấu hình bật recall_memory: bộ nhớ chạy nền làm lệch câu sau và phát sinh phí")


def model_problem(manifest: dict, used: str | None) -> str | None:
    want = manifest.get("model", "gpt-4o-mini")
    if used and not used.startswith(want):
        return f"wrong_model: {used}, cần {want} (fallback, hoặc CHAT_DEFAULT_MODEL chưa đặt)"
    return None


# ---------------------------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------------------------
class HttpBackend:
    def __init__(self, base: str, usage_db: str | None = None):
        self.base, self.usage_db, self.tokens = base.rstrip("/"), usage_db, {}

    def _login(self, role: str) -> str:
        email = os.environ.get(f"RAG_EVAL_{role}_EMAIL")
        password = os.environ.get(f"RAG_EVAL_{role}_PASSWORD")
        if not email or not password:
            raise Stop(f"Thiếu RAG_EVAL_{role}_EMAIL / _PASSWORD")
        body = self._open("POST", "/auth/login", {"email": email, "password": password}, None, 30)
        return json.loads(body)["access_token"]

    def _open(self, method, path, payload, token, timeout) -> bytes:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raise ApiError(exc.code, exc.read().decode("utf-8", "replace")) from None

    def _call(self, role, method, path, payload=None, timeout=60) -> bytes:
        if role not in self.tokens:
            self.tokens[role] = self._login(role)
        try:
            return self._open(method, path, payload, self.tokens[role], timeout)
        except ApiError as exc:
            if exc.status != 401:    # 401 = bị chặn trước khi xử lý, gửi lại an toàn
                raise
            self.tokens[role] = self._login(role)
            return self._open(method, path, payload, self.tokens[role], timeout)

    def knowledge_base(self, agent_id):
        return json.loads(self._call("CREATOR", "GET", f"/agents/{agent_id}/knowledge-base"))

    def put_config(self, agent_id, config):
        return json.loads(self._call("CREATOR", "PUT", f"/agents/{agent_id}/rag-config", config))["rag_config"]

    def get_config(self, agent_id):
        return json.loads(self._call("CREATOR", "GET", f"/agents/{agent_id}/rag-config"))["rag_config"]

    def get_state(self, agent_id):
        """{"config", "mode"}; mode None khi backend cũ chưa có Automatic/Custom (trước V18)."""
        body = json.loads(self._call("CREATOR", "GET", f"/agents/{agent_id}/rag-config"))
        return {"config": body["rag_config"], "mode": body.get("mode")}

    def put_automatic(self, agent_id):
        return json.loads(self._call("CREATOR", "PUT", f"/agents/{agent_id}/rag-config/automatic"))["rag_config"]

    def delete_config(self, agent_id):
        self._call("CREATOR", "DELETE", f"/agents/{agent_id}/rag-config")

    def retrieval_test(self, agent_id, question):
        # Cố ý KHÔNG gửi top_k: backend sẽ bỏ context_chars khi có top_k.
        body = self._call("CREATOR", "POST", f"/agents/{agent_id}/rag-config/retrieval-test", {"question": question})
        return json.loads(body)["hits"]

    def create_conversation(self, agent_id):
        return json.loads(self._call("BUYER", "POST", "/conversations", {"agent_id": agent_id}))["id"]

    def assistant_message(self, conversation_id):
        body = json.loads(self._call("BUYER", "GET", f"/conversations/{conversation_id}/messages"))
        items = body["items"]
        return next((m for m in items if m["role"] == "assistant"), None)

    def send(self, conversation_id, question):
        raw = self._call("BUYER", "POST", f"/conversations/{conversation_id}/messages", {"content": question}, 180)
        return parse_sse(raw.decode("utf-8"))

    def usage(self, message_id) -> dict:
        """usage_logs của tin nhắn (token, chi phí thượng nguồn). Cần --usage-db <tên container postgres>."""
        if not self.usage_db:
            return {}
        sql = ("SELECT token_input, token_output, cost_upstream FROM usage_logs WHERE message_id = "
               f"'{uuid.UUID(message_id)}'")
        done = subprocess.run(["docker", "exec", self.usage_db, "psql", "-U", "conduit", "-d", os.environ.get("RAG_EVAL_USAGE_DBNAME", "conduit"), "-At",
                               "-F", "|", "-c", sql], capture_output=True, text=True, timeout=30)
        fields = done.stdout.strip().split("|")
        if done.returncode or len(fields) != 3 or not fields[0]:
            return {}
        return {"token_input": int(fields[0]), "token_output": int(fields[1]), "cost_usd": float(fields[2] or 0)}


def parse_sse(text: str) -> dict:
    message, error = None, None
    for block in text.replace("\r\n", "\n").split("\n\n"):
        name, data = None, []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
        if name == "done":
            message = json.loads("\n".join(data))["message"]
        elif name == "error":
            error = json.loads("\n".join(data)).get("message", "unknown")
    if error or message is None:
        raise ApiError(200, error or "stream kết thúc không có event done")
    return message


class MockBackend:
    """Backend giả trong bộ nhớ: cắt tài liệu bằng chunker thật, xếp hạng theo số từ chung. Chỉ để kiểm runner."""

    def __init__(self, manifest: dict, data: dict):
        self.data, self.manifest = data, manifest
        self.agent_data = {a: (ds, code) for ds, spec in manifest["datasets"].items()
                           for code, a in spec["agents"].items()}
        self.files = {ds: {v: k for k, v in spec.get("files", {}).items()} for ds, spec in manifest["datasets"].items()}
        self.configs, self.modes, self.conversations, self.sent = {}, {}, {}, 0

    def file_name(self, ds, doc_id):
        return self.files[ds].get(doc_id, doc_id + ".md")

    def get_config(self, agent_id):
        return self.configs.get(agent_id)

    def get_state(self, agent_id):
        return {"config": self.configs.get(agent_id), "mode": self.modes.get(agent_id)}

    def put_automatic(self, agent_id):
        self.configs[agent_id], self.modes[agent_id] = default_rag_config("R1"), "automatic"
        return self.configs[agent_id]

    def delete_config(self, agent_id):
        self.configs.pop(agent_id, None)
        self.modes.pop(agent_id, None)

    def knowledge_base(self, agent_id):
        ds, code = self.agent_data[agent_id]
        chunking = (rag_config_for(self.manifest, ds, code) or default_rag_config("R1"))["chunking"]
        return [{"id": f"{agent_id}-{d}", "file_name": self.file_name(ds, d), "status": "ready", "created_at": "mock",
                 "chunking_used": dict(chunking)}
                for d in self.data[ds]["docs"]]

    def put_config(self, agent_id, config):
        self.configs[agent_id], self.modes[agent_id] = config, "custom"    # như PUT của backend
        return config

    def retrieval_test(self, agent_id, question):
        ds, _ = self.agent_data[agent_id]
        chunking = self.configs[agent_id]["chunking"]
        params = dict(chunking["params"])
        params["size"] = params.pop("chunk_size")
        params.pop("metadata_prefix", None)      # như locate: tiền tố không đổi ranh giới đoạn
        words = set(e.normalize_answer(question).split())
        items = []
        for doc_id, text in self.data[ds]["docs"].items():
            for c in chunk(text, chunking["method"], params):
                overlap = len(words & set(e.normalize_answer(c.text).split()))
                items.append((-overlap, doc_id, c.index, c.text))
        picked = e.select([{"len": len(t), "doc": d, "i": i, "text": t, "o": o} for o, d, i, t in sorted(items)],
                          CONTEXT_CHARS)
        return [{"source_file": self.file_name(ds, p["doc"]), "chunk_index": p["i"], "text": p["text"],
                 "distance": round(1 / (1 - p["o"]), 4)} for p in picked]

    def create_conversation(self, agent_id):
        cid = f"conv-{len(self.conversations)}"
        self.conversations[cid] = {"agent": agent_id}
        return cid

    def assistant_message(self, conversation_id):
        return self.conversations[conversation_id].get("message")

    def send(self, conversation_id, question):
        self.sent += 1
        hits = self.retrieval_test(self.conversations[conversation_id]["agent"], question)
        message = {"id": str(uuid.uuid4()), "role": "assistant", "content": " ".join(hits[0]["text"].split()[:12]),
                   "answer_status": "ANSWERED", "model_used": "gpt-4o-mini-mock", "latency_ms": 1, "credit_charged": 0,
                   "rag_sources": [{"source_file": h["source_file"], "chunk_index": h["chunk_index"]} for h in hits]}
        self.conversations[conversation_id]["message"] = message
        return message

    def usage(self, message_id):
        return {"token_input": 1000, "token_output": 20, "cost_usd": 0.0}


# ---------------------------------------------------------------------------------------------
# Lưu trữ để chạy tiếp
# ---------------------------------------------------------------------------------------------
K3_VERSION = "1960dd711e0b271c8dcb19d192d3752bc2692c3ee4c5bf43a29c26ecd60301cc"    # run_info.json của mọi lần đo K3


class Store:
    def __init__(self, path: str, refresh: bool = False):
        self.refresh = refresh
        if path != ":memory:":
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def get(self, key):
        row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, json.dumps(value, ensure_ascii=False)))
        self.db.commit()


def bind_provider(store: "Store", provider: str, replay: bool) -> None:
    """Mỗi kho cache chỉ thuộc MỘT nhà cung cấp (openai hoặc fake), để câu trả lời giả không lọt vào kết quả thật.
    Kho chưa đóng dấu mà đã có dữ liệu thì không biết nguồn: chỉ cho đọc lại (--replay-version)."""
    stamped = store.get("provider")
    if stamped == provider:
        return
    if stamped is not None:
        raise Stop(f"Kho cache này thuộc nhà cung cấp {stamped!r}, không dùng cho {provider!r}")
    if not replay:
        if store.db.execute("SELECT 1 FROM kv LIMIT 1").fetchone():
            raise Stop("Kho cache đã có dữ liệu nhưng không ghi nguồn: dùng --store mới")
        store.put("provider", provider)


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def legacy_version() -> str:
    return digest([(BACKEND / p).read_text(encoding="utf-8") for p in LEGACY_VERSIONED])


def code_version() -> str:
    """Dấu vân tay phần truy hồi và khung ngữ cảnh. Biến môi trường đọc ở tiến trình runner: phải chạy backend và
    runner cùng bộ biến RAG_*, runner không thấy được môi trường thật của backend."""
    files = [[f, (REPO / f).read_text(encoding="utf-8")] for f in VERSIONED if (REPO / f).exists()]
    return digest(files, [[n, os.environ.get(n)] for n in VERSIONED_ENV])


class ReplayOnly:
    """--replay-version: đọc lại cache của một phiên bản mã cũ. Mọi lượt có phí đều bị chặn, thiếu là dừng."""

    def __init__(self, backend):
        self.backend = backend

    def __getattr__(self, name):
        if name == "retrieval_test":
            # Cache không lưu danh sách rỗng, nên câu thiếu là câu bị cổng chặn hoặc câu chưa đo. Trả rỗng: nếu lượt
            # trước cổng cũng thiếu thì thành lỗi empty_retrieval, nếu khoảng cách không vượt ngưỡng thì
            # gate_contradiction báo lỗi. Không trường hợp nào lọt thành kết quả hợp lệ.
            return lambda agent_id, question: []
        if name in ("create_conversation", "send"):
            raise Stop("Đang đọc lại cache cũ (--replay-version) mà thiếu một lượt trong cache: không gọi API")
        return getattr(self.backend, name)


# ---------------------------------------------------------------------------------------------
# Dữ liệu và kho
# ---------------------------------------------------------------------------------------------
def read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def load_dataset(spec: dict) -> dict:
    docs, questions = {}, []
    for folder in spec["data"]:
        base = pathlib.Path(folder)
        base = base if base.is_absolute() else e.HERE / base
        for d in read_jsonl(base / "docs.jsonl"):
            if docs.setdefault(d["doc_id"], d["text"]) != d["text"]:
                raise Stop(f"Hai thư mục cho nội dung khác nhau của tài liệu {d['doc_id']}")
        for q in read_jsonl(base / "questions.jsonl"):
            if "answerable" not in q and "answers" not in q:
                # Không đoán: thiếu đáp án KHÔNG có nghĩa là câu không trả lời được (vd. prepared-76b).
                raise Stop(f"{base.name}: câu {q['qid']} không có nhãn answers/answerable")
            q.setdefault("answerable", bool(q.get("answers")))
            if spec.get("question_mode") == "title+question":
                title = docs[q["doc_id"]].split("\n", 1)[0]
                if not title.startswith("# "):
                    raise Stop(f"Tài liệu {q['doc_id']} không có dòng tên bài '# ...'")
                q["original_question"], q["question"] = q["question"], title[2:].strip() + " " + q["question"]
            elif spec.get("question_mode") not in (None, "original"):
                raise Stop(f"question_mode lạ: {spec['question_mode']}")
            questions.append(q)
    if len({q["qid"] for q in questions}) != len(questions):
        raise Stop("Trùng qid trong bộ câu hỏi")
    return {"docs": docs, "questions": questions}


def check_knowledge_base(kb: list[dict], spec: dict, docs: dict, config: dict) -> tuple[dict, str]:
    """Kho của agent phải đúng danh sách tài liệu, đã ready và được NẠP bằng đúng cách cắt của cấu hình (đổi cấu hình
    không lập lại chỉ mục cũ). Trả về (tên file -> doc_id, dấu vân tay kho)."""
    declared = spec.get("files") or {}
    mapping = {}
    for item in kb:
        name = item["file_name"]
        doc_id = declared.get(name, name.rsplit(".", 1)[0])
        if item["status"] != "ready":
            raise Stop(f"Tài liệu {name} chưa ready ({item['status']})")
        if doc_id not in docs:
            raise Stop(f"Kho có tài liệu ngoài danh sách: {name}")
        if doc_id in mapping.values():
            raise Stop(f"Kho nạp trùng tài liệu {doc_id}")
        used = item.get("chunking_used") or {}
        want, got = config["chunking"], used.get("params") or {}
        if used.get("method") != want["method"] or any(got.get(k) != v for k, v in want["params"].items()):
            raise Stop(f"Tài liệu {name} được nạp bằng {used.get('method')} {got}, cần {want}: phải nạp lại")
        mapping[name] = doc_id
    if set(mapping.values()) != set(docs):
        raise Stop(f"Kho thiếu {len(set(docs) - set(mapping.values()))} tài liệu so với danh sách")
    return mapping, digest(sorted((i["file_name"], i["created_at"], i.get("chunking_used")) for i in kb))


def locate(hit: dict, mapping: dict, chunks: dict, docs: dict, config: dict, cache: dict) -> tuple | None:
    """(doc_id, đầu, cuối, độ dài) của đoạn API trả về; None nếu không định vị được (không đoán)."""
    doc_id = mapping.get(hit["source_file"])
    if doc_id is None:
        return None
    if doc_id not in cache:
        params = dict(config["chunking"]["params"])
        params["size"] = params.pop("chunk_size")
        # K2b: tiền tố chỉ vào embedding/BM25, API trả chunk_text gốc, ranh giới đoạn như kho không tiền tố
        # (review K6 26/12: trước đây R3/R4 ném ValueError ở đây).
        params.pop("metadata_prefix", None)
        cache[doc_id] = chunk(docs[doc_id], config["chunking"]["method"], params)
    i, text = hit["chunk_index"], hit["text"]
    if i is not None and 0 <= i < len(cache[doc_id]) and cache[doc_id][i].text == text:
        start = cache[doc_id][i].start_char
    else:
        start = docs[doc_id].find(text)
        if start < 0 or docs[doc_id].find(text, start + 1) >= 0:
            return None
    return doc_id, start, start + len(text), len(text)


# ---------------------------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------------------------
# Giá gpt-4o-mini và text-embedding-3-small (USD/token) và trần đầu ra của từng lời gọi.
CHAT_IN_USD, CHAT_OUT_USD, EMBED_USD = 0.15e-6, 0.60e-6, 0.02e-6
CHAT_MAX_OUTPUT = 1024          # app.chat.max-tokens
SUGGEST_MAX_OUTPUT, REWRITE_MAX_OUTPUT = 150, 64    # ai-service/suggestions.py, query_analysis.py
BYTES_PER_CHAR = 2              # tiếng Việt ~1,3 byte/ký tự; một token không ngắn hơn một byte nên byte là trần token


def embed_ceiling_usd(question: str) -> float:
    return len(question.encode("utf-8")) * EMBED_USD


def suggestion_ceiling_usd(question: str) -> float:
    # tối đa 2 đoạn x 600 ký tự + câu hỏi + chỉ dẫn hệ thống
    return ((1200 + 2000) * BYTES_PER_CHAR + len(question.encode("utf-8"))) * CHAT_IN_USD \
        + SUGGEST_MAX_OUTPUT * CHAT_OUT_USD


def turn_ceiling_usd(config: dict, question: str) -> float:
    """Chi phí xấu nhất của MỘT lượt chat: embedding câu hỏi, chat, gợi ý khi từ chối, viết lại câu hỏi nếu bật."""
    if enabled(config, "recall_memory"):
        raise Stop("recall_memory chưa được dự toán (thêm embedding và lời gọi rút trí nhớ): tắt trước khi chạy")
    params = (enabled(config, "retrieve") or {}).get("params") or {}
    chunks = params.get("max_chunks", 20)
    chars = params.get("context_chars") or config.get("top_k", 5) * 4000
    # đoạn đầu được giữ dù dài hơn ngân sách (tối đa 4.000 ký tự); 250 ký tự nhãn mỗi đoạn; 4.000 cho chỉ dẫn và khung
    size = (chars + 4000 + chunks * 250 + 4000) * BYTES_PER_CHAR + len(question.encode("utf-8"))
    usd = size * CHAT_IN_USD + CHAT_MAX_OUTPUT * CHAT_OUT_USD + embed_ceiling_usd(question) \
        + suggestion_ceiling_usd(question)
    if enabled(config, "rewrite_query"):
        usd += (len(question.encode("utf-8")) + 4000) * CHAT_IN_USD + REWRITE_MAX_OUTPUT * CHAT_OUT_USD
    return usd


def call_kind(row: dict) -> str:
    if "embedding" in (row.get("call_type") or ""):
        return "embedding"
    return {CHAT_MAX_OUTPUT: "chat", SUGGEST_MAX_OUTPUT: "suggestion",
            REWRITE_MAX_OUTPUT: "rewrite"}.get(row.get("max_tokens"), "other")


def embedded_text(row: dict) -> str:
    sent = row.get("sent")    # LiteLLM gói input của embedding thành [{"role": "user", "content": ...}]
    parts = [sent] if isinstance(sent, str) else sent or []
    return " ".join(x.get("content", "") if isinstance(x, dict) else str(x) for x in parts)


def within(part: str, question: str) -> bool:
    """Chữ đem embed là câu hỏi, hoặc câu hỏi đã bỏ tiêu đề tài liệu (document_scope): các từ nằm trong câu, đúng thứ tự."""
    words = iter(question.split())
    return bool(part.split()) and all(w in words for w in part.split())


class CallLog:
    """Tệp EVAL_CALL_LOG của LiteLLM, nhìn từ máy host. Runner gửi tuần tự, nên phần tệp sinh ra trong lúc một lượt chat
    đang chạy là lời gọi của đúng lượt đó; lưu chúng vào bản ghi của lượt để đối soát, không phải ghép lại về sau."""

    def __init__(self, path: str, wait: float = 30.0):
        self.path, self.wait = pathlib.Path(path), wait

    def mark(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    def since(self, mark: int) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as fh:
            fh.seek(mark)
            data = fh.read()
        # dòng cuối có thể đang được ghi dở: chỉ đọc các dòng đã kết thúc
        return [json.loads(x) for x in data[:data.rfind(b"\n") + 1].decode("utf-8").splitlines() if x.strip()]

    def turn(self, mark: int, question: str, expect_suggestion: bool) -> list[dict]:
        """[embedding câu hỏi, chat, gợi ý nếu có] của lượt vừa xong. Thiếu hoặc thừa lời gọi chat thì dừng."""
        deadline = time.monotonic() + self.wait
        while True:
            rows = self.since(mark)
            chats = [r for r in rows if call_kind(r) == "chat"]
            if len(chats) > 1:
                raise Stop(f"call_log: {len(chats)} lời gọi chat trong một lượt (retry hoặc có lưu lượng khác)")
            if chats:
                chat = chats[0]
                if chat["sent"][-1]["content"] != question:
                    raise Stop("call_log: lời gọi chat trong lượt này mang câu hỏi khác")
                embeds = [r for r in rows if call_kind(r) == "embedding" and r["start"] <= chat["start"]
                          and within(embedded_text(r), question)]
                suggestions = [r for r in rows if call_kind(r) == "suggestion" and r["start"] >= chat["start"]]
                if embeds and (suggestions or not expect_suggestion):
                    return [max(embeds, key=lambda r: r["start"]), chat] + suggestions[:1]
            if time.monotonic() > deadline:
                raise Stop("call_log: thiếu lời gọi trong EVAL_CALL_LOG sau khi chờ (mất log prompt)")
            time.sleep(0.2)


def turn_costs(record: dict) -> tuple[float | None, float | None]:
    """(USD embedding câu hỏi, USD gợi ý) từ lời gọi đã lưu trong bản ghi; None = không đủ dữ liệu, không phải 0."""
    calls = record.get("calls")
    if not calls:
        return None, None
    by_kind = {call_kind(c): c for c in calls}
    embed = (by_kind.get("embedding") or {}).get("prompt_tokens")
    suggestion = by_kind.get("suggestion")
    if suggestion:
        tokens = suggestion.get("prompt_tokens")
        usd = None if not tokens else (tokens * CHAT_IN_USD
                                       + (suggestion.get("completion_tokens") or 0) * CHAT_OUT_USD)
    else:
        refused = (record.get("message") or {}).get("answer_status") == "INSUFFICIENT_EVIDENCE"
        usd = None if refused and (record.get("post_hits") or record.get("pre_hits")) else 0.0
    return (embed * EMBED_USD if embed else None), usd


def p95(values: list[float]) -> float | None:
    """p95 nội suy tuyến tính; runner và blind_grading.py dùng chung."""
    return round(float(np.percentile(values, 95)), 3) if values else None


class Guard:
    """Trần lượt chat và trần tiền. Giữ chỗ chi phí xấu nhất TRƯỚC mỗi yêu cầu; lỗi hoặc thiếu usage thì giữ nguyên
    mức trần. Có store thì sổ được lưu cùng cache, chạy tiếp không bị đặt lại về 0."""

    def __init__(self, max_calls: int, max_usd: float, store: "Store | None" = None):
        self.max_calls, self.max_usd, self.store, self.errors = max_calls, max_usd, store, 0
        saved = (store.get("ledger") if store else None) or {}
        self.calls, self.usd = saved.get("calls", 0), saved.get("usd", 0.0)
        self.retrievals = saved.get("retrievals", 0)    # retrieval-test của runner, ngoài các lượt chat
        self.verify_usage = False    # bật ở --mode real: thiếu usage hoặc sai giá thì giữ nguyên phần giữ chỗ và dừng
        self.call_log: CallLog | None = None    # --mode real: lưu lời gọi thực của từng lượt vào bản ghi

    def _save(self):
        if self.store:
            self.store.put("ledger", {"calls": self.calls, "usd": self.usd, "retrievals": self.retrievals})

    def before_retrieval(self, ceiling: float):
        self.reserve(ceiling)
        self.retrievals += 1
        self._save()

    def reserve(self, usd: float):
        if self.usd + usd > self.max_usd:
            raise Stop(f"Sắp vượt trần {self.max_usd} USD (đã dùng và giữ chỗ khoảng {self.usd:.4f})")
        self.usd += usd
        self._save()

    def before_chat(self, ceiling: float):
        if self.calls >= self.max_calls:
            raise Stop(f"Đạt trần {self.max_calls} lượt chat")
        self.reserve(ceiling)
        self.calls += 1
        self._save()

    def settle(self, ceiling: float, cost: float | None, refused: bool, question: str):
        """Thay phần giữ chỗ bằng chi phí thật. cost_usd (usage_logs) chỉ gồm lời gọi chat, nên cộng thêm trần của
        embedding câu hỏi và của lời gọi gợi ý khi từ chối."""
        if cost is None:
            return
        extra = embed_ceiling_usd(question) + (suggestion_ceiling_usd(question) if refused else 0)
        self.usd += cost + extra - ceiling
        self._save()


def usage_problem(usage: dict) -> str | None:
    """usage_logs của một lượt chat phải đủ token và cost_upstream đúng giá gpt-4o-mini (các cấu hình này không bật
    web search, không có phí tìm kiếm). Giá 0 trong model_pricing hoặc đổi tên model làm cost bằng 0: bị bắt ở đây."""
    tin, tout, cost = usage.get("token_input"), usage.get("token_output"), usage.get("cost_usd")
    if not tin or not tout or cost is None:
        return f"thiếu usage {usage}"
    expected = tin * CHAT_IN_USD + tout * CHAT_OUT_USD
    if abs(cost - expected) > expected * 1e-3:
        return f"cost_upstream {cost} không khớp giá ({expected:.8f} cho {tin}+{tout} token)"
    return None


def ask(backend, store: Store, key: str, agent_id: str, question: str, guard: Guard, retry_errors: bool,
        config: dict, has_excerpts: bool = True) -> dict:
    """Một lượt chat, không bao giờ gửi lại câu đã gửi (lượt chat không idempotent: trừ credit, gọi LLM)."""
    saved = store.get(key)
    if saved and not (retry_errors and saved.get("error")):
        if saved.get("error", "").startswith(("usage_check", "call_log")):
            raise Stop(saved["error"])
        return saved
    pending = store.get("pending:" + key)
    if pending:
        message = backend.assistant_message(pending)
        if message and message.get("content"):
            record = {"conversation_id": pending, "message": message, "wall_seconds": None, "adopted": True}
        else:
            record = {"conversation_id": pending, "error": "unknown_outcome: đã gửi nhưng không thấy trả lời"}
        store.put(key, record)
        store.put("pending:" + key, None)
        if not (retry_errors and record.get("error")):
            return record
    ceiling = turn_ceiling_usd(config, question)
    guard.before_chat(ceiling)
    conversation_id = backend.create_conversation(agent_id)
    store.put("pending:" + key, conversation_id)
    mark = guard.call_log.mark() if guard.call_log else 0
    start = time.perf_counter()
    try:
        message = backend.send(conversation_id, question)
        record = {"conversation_id": conversation_id, "message": message,
                  "wall_seconds": round(time.perf_counter() - start, 3), "usage": backend.usage(message["id"])}
        guard.errors = 0
        bad = usage_problem(record["usage"]) if guard.verify_usage else None
        if bad:    # không settle: giữ nguyên mức trần đã giữ chỗ
            record["error"] = "usage_check: " + bad
            store.put(key, record)
            store.put("pending:" + key, None)
            raise Stop(record["error"])
        if guard.call_log:
            try:
                record["calls"] = guard.call_log.turn(
                    mark, question, has_excerpts and message.get("answer_status") == "INSUFFICIENT_EVIDENCE")
            except Stop as exc:    # như usage_check: giữ phần giữ chỗ, lưu lượt đã gửi, dừng
                record["error"] = str(exc)
                store.put(key, record)
                store.put("pending:" + key, None)
                raise
        guard.settle(ceiling, record["usage"].get("cost_usd"), message.get("answer_status") == "INSUFFICIENT_EVIDENCE",
                     question)
    except (ApiError, urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        record = {"conversation_id": conversation_id, "error": str(exc)[:300]}
        guard.errors += 1
    store.put(key, record)
    store.put("pending:" + key, None)
    if guard.errors >= MAX_CONSECUTIVE_ERRORS:
        raise Stop(f"{guard.errors} lỗi liên tiếp, lỗi cuối: {record['error']}")
    return record


def context_problem(message: dict | None, post_hits: list) -> str | None:
    """Truy hồi có đoạn qua cổng mà lượt chat không nhận khung ngữ cảnh: backend nuốt lỗi truy hồi rồi trả lời trơn.
    Dấu hiệu: ChatService chỉ đặt answer_status khi khung ngữ cảnh đã được gửi (ReferenceContext.requiresStatus). Có
    đoạn thì status là ANSWERED/PARTIAL/INSUFFICIENT_EVIDENCE/UNKNOWN, không bao giờ null. Khác bản của Khoa (xét
    rag_sources rỗng) ở chỗ lượt nhận lại qua GET cũng kiểm được, và lượt từ chối thật không bị nghi nhầm."""
    if not message or not post_hits or "answer_status" not in message or message["answer_status"] is not None:
        return None
    return f"no_context_sent: truy hồi có {len(post_hits)} đoạn mà lượt chat không có ngữ cảnh"


def gate_contradiction(config: dict, pre: dict, post: dict) -> str | None:
    """Sau cổng rỗng nhưng trước cổng có đoạn đạt ngưỡng: đó là lỗi truy hồi tạm thời, không phải cổng chặn."""
    limit = ((enabled(config, "filter_relevance") or {}).get("params") or {}).get("max_distance")
    if limit is None or post.get("hits") != [] or not pre.get("hits"):
        return None
    near = min((h["distance"] for h in pre["hits"] if h.get("distance") is not None), default=None)
    if near is None or near > limit:
        return None
    return f"retrieval_failed: rỗng sau cổng dù đoạn gần nhất cách {near:.4f} <= {limit}"


def question_too_long(text: str) -> bool:
    # @Size của Java đếm đơn vị UTF-16, kể cả khi câu hỏi có emoji.
    return len(text.encode("utf-16-le")) > 2 * MAX_QUESTION_CHARS


def retrieve_all(backend, store: Store, agent: str, kb_print: str, effective: dict, version: str,
                 questions: list[dict], guard: Guard | None = None) -> dict:
    out = {}
    for q in questions:
        key = "ret:" + digest(agent, kb_print, effective, version, q["question"])
        found = store.get(key)
        if found is None and version != K3_VERSION and not store.refresh and store.get(
                "ret:" + digest(agent, kb_print, effective, K3_VERSION, q["question"])) is not None:
            raise Stop("Câu này đã có trong cache K3 nhưng mã truy hồi đã đổi từ đó. Chọn --replay-version "
                       f"{K3_VERSION[:12]} (đọc lại số cũ, 0 lượt gọi) hoặc --refresh (đo lại, tốn embedding)")
        if found is None or found.get("hits") == [] or found.get("error") == "question_too_long_for_retrieval_test":
            if question_too_long(q["question"]):
                found = {"error": "question_too_long_for_retrieval_test"}
            else:
                if guard:
                    guard.before_retrieval(embed_ceiling_usd(q["question"]))
                found = {"hits": backend.retrieval_test(agent, q["question"])}
            # Không lưu danh sách rỗng: backend nuốt lỗi truy hồi (embedding, DB) thành danh sách rỗng, giống hệt lúc
            # cổng chặn hết. Lưu vào cache thì lỗi tạm thời thành kết quả vĩnh viễn (27/12: 926 bản ghi rỗng từ đợt
            # chạy thiếu bộ nhớ làm hỏng Qasper R1 và ConditionalQA R2). Câu bị cổng chặn thật chỉ tốn thêm 1 lượt.
            if found.get("hits") != []:
                store.put(key, found)
        out[q["qid"]] = found
    return out


def retrieve_both(backend, store: Store, agent: str, kb_print: str, config: dict, version: str,
                  questions: list[dict], guard: Guard | None = None) -> tuple[dict, dict, dict]:
    """(trước cổng, sau cổng, cấu hình thực chạy). Để lại trên agent đúng cấu hình thật cho bước chat.
    Cổng gate_only không đổi danh sách khi còn ít nhất một đoạn, nên chỉ hỏi lại câu bị cổng chặn hết (đỡ một lần
    embedding mỗi câu). Lọc từng đoạn thì phải hỏi lại mọi câu."""
    effective = backend.put_config(agent, config)
    post = retrieve_all(backend, store, agent, kb_print, effective, version, questions, guard)
    gate = enabled(effective, "filter_relevance")
    if gate is None:
        return dict(post), post, effective
    gate_only = bool((gate.get("params") or {}).get("gate_only"))
    again = [q for q in questions if "error" not in post[q["qid"]] and (not gate_only or not post[q["qid"]]["hits"])]
    pre = dict(post)
    if again:
        pure = backend.put_config(agent, pure_retrieval(config))
        pre.update(retrieve_all(backend, store, agent, kb_print, pure, version, again, guard))
        backend.put_config(agent, config)
    return pre, post, effective


def restore_config(backend, store: Store, agent: str) -> None:
    saved = store.get("orig:" + agent)
    if saved is None:
        return
    try:
        if saved["config"] is None:
            backend.delete_config(agent)
        elif saved.get("mode") != "automatic":
            backend.put_config(agent, saved["config"])
        elif backend.put_automatic(agent) != saved["config"]:
            # Ảnh chụp Automatic của agent khác bản hiện hành: giữ đúng cấu hình, không lặng lẽ nâng cấp agent.
            backend.put_config(agent, saved["config"])
            print(f"CẢNH BÁO: agent {agent} giữ cấu hình Automatic đời cũ, đã trả đúng cấu hình nhưng ở chế độ Custom")
            return    # giữ bản ghi orig để còn dấu vết
        store.put("orig:" + agent, None)
    except (ApiError, urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        print(f"CẢNH BÁO: chưa khôi phục được cấu hình của agent {agent}: {exc}")


def run(manifest: dict, datasets: list[str], codes: list[str], backend, store: Store, guard: Guard,
        raw_path: pathlib.Path, retry_errors: bool = False, max_q: int | None = None,
        replay_version: str | None = None, only: dict | None = None) -> str | None:
    """Ghi raw.jsonl; trả về lý do dừng sớm (None nếu chạy hết)."""
    version = replay_version or code_version()
    paid = None if replay_version else guard    # đọc lại cache thì không có lượt gọi nào để giữ chỗ
    backend = ReplayOnly(backend) if replay_version else backend
    touched: list[str] = []
    with raw_path.open("w", encoding="utf-8") as raw:
        try:
            for ds in datasets:
                spec = manifest["datasets"][ds]
                data = load_dataset(spec)
                questions = pick(data["questions"], only, ds)[:max_q]
                for code in codes:
                    config = rag_config_for(manifest, ds, code)
                    if config is None or code not in spec["agents"]:
                        print(f"  {ds} {code}: bỏ qua ({PENDING_NOTE if config is None else 'chưa khai agent'})")
                        continue
                    check_config(config)
                    agent = spec["agents"][code]
                    mapping, kb_print = check_knowledge_base(backend.knowledge_base(agent), spec, data["docs"], config)
                    if store.get("orig:" + agent) is None:    # lưu một lần, sống qua cả khi tiến trình bị giết
                        store.put("orig:" + agent, backend.get_state(agent))
                    touched.append(agent)
                    pre_all, post_all, effective = retrieve_both(backend, store, agent, kb_print, config, version,
                                                                 questions, paid)
                    cache = {}
                    for q in questions:
                        pre, post = pre_all[q["qid"]], post_all[q["qid"]]
                        record = {"dataset": ds, "config": code, "qid": q["qid"], "agent_id": agent,
                                  "effective_config": effective, "kb_fingerprint": kb_print, "question": q}
                        if "error" in pre or "error" in post:
                            record["error"] = pre.get("error") or post["error"]
                        elif not pre["hits"]:
                            # kho vector có tài liệu mà không trả đoạn nào = truy hồi lỗi ngầm (backend nuốt lỗi)
                            record["error"] = "empty_retrieval"
                        elif gate_contradiction(effective, pre, post):
                            record["error"] = gate_contradiction(effective, pre, post)
                        else:
                            for phase, found in (("pre", pre), ("post", post)):
                                record[f"{phase}_hits"] = found["hits"]
                                record[f"{phase}_spans"] = [
                                    locate(h, mapping, {}, data["docs"], effective, cache) for h in found["hits"]]
                            key = "chat:" + digest(ds, q["qid"], q["question"], agent, kb_print, effective, version,
                                                   manifest.get("model"), manifest.get("instructions_sha"),
                                                   [h["text"] for h in post["hits"]])
                            record |= ask(backend, store, key, agent, q["question"], guard, retry_errors, effective,
                                          bool(post["hits"] or pre["hits"]))
                            wrong = (model_problem(manifest, (record.get("message") or {}).get("model_used"))
                                     or context_problem(record.get("message"), post["hits"]))
                            if wrong:    # đánh dấu lỗi để không bị tính điểm và --retry-errors hỏi lại
                                record["error"] = wrong
                                store.put(key, {k: record[k] for k in ("conversation_id", "message", "error")})
                        raw.write(json.dumps(record, ensure_ascii=False) + "\n")
                        raw.flush()
                        if record.get("error", "").startswith(("wrong_model", "no_context_sent")):
                            raise Stop(record["error"])
                    if check_knowledge_base(backend.knowledge_base(agent), spec, data["docs"], config)[1] != kb_print:
                        raise Stop(f"Kho của agent {agent} đã đổi trong lúc chạy, kết quả {ds} {code} không dùng được")
        except (Stop, ApiError, urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            return str(exc)
        finally:
            for agent in dict.fromkeys(touched):
                restore_config(backend, store, agent)
    return None


# ---------------------------------------------------------------------------------------------
# Xử lý kết quả
# ---------------------------------------------------------------------------------------------
def process(record: dict) -> dict:
    q, message = record["question"], record.get("message")
    row = {"dataset": record["dataset"], "config": record["config"], "qid": q["qid"],
           "answerable": q["answerable"], "error": record.get("error", "")}
    if "post_hits" in record:
        for phase in ("pre", "post"):
            spans = record[f"{phase}_spans"]
            row[f"{phase}_n_chunks"] = len(spans)
            row[f"{phase}_chars"] = sum(len(h["text"]) for h in record[f"{phase}_hits"])
            row[f"{phase}_unlocated"] = sum(s is None for s in spans)
            if q["answerable"] and q.get("evidence") and all(s is not None for s in spans):
                found = [tuple(s) for s in spans]
                row[f"{phase}_recall"] = round(budget_recall(found, q, 10 ** 9), 4) if found else 0.0
                row[f"{phase}_precision"] = None if not found else round(sum(
                    s[0] == q["doc_id"] and any(min(s[2], ev["end"]) > max(s[1], ev["start"]) for ev in q["evidence"])
                    for s in found) / len(found), 4)
                row[f"{phase}_right_doc"] = int(any(s[0] == q["doc_id"] for s in found))
        row["ctx_recall"], row["ctx_precision"] = row.get("post_recall"), row.get("post_precision")
        row["gated"] = int(not record["post_hits"])
        if message is not None and not record["post_hits"] and "answer_status" in message:
            # Cổng chặn hết mà status null: không phân biệt được chào hỏi với mất khung ngữ cảnh. Đếm riêng để đọc tay.
            row["context_unverified"] = int(message["answer_status"] is None)
        row.update(rag_secondary.retrieval_metrics(q, record["pre_spans"], record["post_spans"]))
    if message is None:
        return row
    answer, status = message.get("content") or "", message.get("answer_status")
    usage = record.get("usage") or {}
    row.update(answer=answer, status=status, refused=int(status == "INSUFFICIENT_EVIDENCE"),
               partial=int(status == "PARTIAL"), model=message.get("model_used"),
               wall_seconds=record.get("wall_seconds"), credit=message.get("credit_charged"),
               token_input=usage.get("token_input"), token_output=usage.get("token_output"),
               cost_usd=usage.get("cost_usd"))
    sent = message.get("rag_sources")
    if sent and "post_hits" in record:
        row["sources_match"] = int([(s["source_file"], s["chunk_index"]) for s in sent]
                                   == [(h["source_file"], h["chunk_index"]) for h in record["post_hits"]])
    if "sources_match" in row:    # thứ tự khác nhau không đổi bằng chứng; tập khác nhau thì có
        row["sources_same_set"] = int(sorted((s["source_file"], s["chunk_index"]) for s in sent)
                                      == sorted((h["source_file"], h["chunk_index"]) for h in record["post_hits"]))
    row.update(rag_secondary.answer_metrics(q["answerable"], row["refused"], answer, row.get("ctx_recall")))
    if q["answerable"] and q.get("answers"):
        f1, em = e.f1_em(answer, q["answers"])
        row.update(f1=round(f1, 4), em=em, answer_recall=round(e.answer_recall(answer, q["answers"]), 4),
                   gold_in_answer=e.gold_in_answer(answer, q["answers"]))
    return row


def mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return (round(float(np.mean(values)), 6), len(values)) if values else (None, 0)


def mean_usd(rows, key):
    """Như mean nhưng đủ chữ số: embedding một câu hỏi cỡ 0,0000004 USD."""
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.mean(values)), 10) if values else None


def summarise(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    summary, tests = [], []
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        mine = [r for r in rows if r["dataset"] == ds]
        for code in dict.fromkeys(r["config"] for r in mine):
            sel = [r for r in mine if r["config"] == code]
            done = [r for r in sel if not r["error"]]           # lỗi kỹ thuật không tính là từ chối
            yes, no = [r for r in done if r["answerable"]], [r for r in done if not r["answerable"]]
            item = {"dataset": ds, "config": code, "n": len(sel), "errors": len(sel) - len(done),
                    "n_answerable": len(yes), "n_unanswerable": len(no)}
            for key in ("ctx_recall", "ctx_precision", "pre_recall", "pre_right_doc", "f1", "em", "answer_recall",
                        "gold_in_answer"):
                item[key], item[key + "_n"] = mean(yes, key)
            item["false_refusal"] = mean(yes, "refused")[0]
            item["negative_rejection"] = mean(no, "refused")[0]
            item["partial_rate"] = mean(done, "partial")[0]
            # USD/câu (tasks.md) = mọi lời gọi lúc hỏi. Chat lấy từ usage_logs; embedding câu hỏi và gợi ý lấy từ
            # call_costs.json (audit_context.py). Thiếu một phần của một câu thì KHÔNG ghi tổng.
            item["cost_chat_usd_per_q"] = mean_usd(done, "cost_usd")
            item["suggestion_calls"] = sum(r.get("refused", 0) for r in done)
            for key in ("cost_embed_usd", "cost_suggestion_usd"):
                complete = done and all(r.get(key) is not None for r in done)
                item[key + "_per_q"] = mean_usd(done, key) if complete else None
            parts = [item[k] for k in ("cost_chat_usd_per_q", "cost_embed_usd_per_q", "cost_suggestion_usd_per_q")]
            item["cost_usd_per_q"] = None if None in parts else round(sum(parts), 10)
            # Khi thiếu ở vài lượt: trung bình trên các lượt đủ dữ liệu, luôn đi kèm số lượt, không thay cột trên.
            complete = [r["cost_usd"] + r["cost_embed_usd"] + r["cost_suggestion_usd"] for r in done
                        if None not in (r.get("cost_usd"), r.get("cost_embed_usd"), r.get("cost_suggestion_usd"))]
            item["cost_complete_n"] = len(complete)
            item["cost_usd_per_q_complete"] = round(float(np.mean(complete)), 10) if complete else None
            item["p95_seconds"] = p95([r["wall_seconds"] for r in done if r.get("wall_seconds") is not None])
            item["context_unverified"] = sum(r.get("context_unverified", 0) for r in done)
            item["sources_mismatch"] = sum(r.get("sources_match") == 0 for r in done)
            item["sources_set_mismatch"] = sum(r.get("sources_same_set") == 0 for r in done)
            item["unlocated_chunks"] = sum(r.get("post_unlocated", 0) for r in done)
            summary.append(item)
        family = []
        for a, b, metric in MAIN_TESTS:
            pick = lambda c: {r["qid"]: r[metric] for r in mine  # noqa: E731
                              if r["config"] == c and not r["error"] and r.get(metric) is not None}
            left, right = pick(a), pick(b)
            qids = sorted(left.keys() & right.keys())
            if qids:
                family.append({"dataset": ds, "test": f"{a}-{b}", "metric": metric} | rag_stats.paired(
                    [left[q] for q in qids], [right[q] for q in qids]))
        for t, p in zip(family, rag_stats.holm([t["p"] for t in family])):
            t["p_holm"] = p
        tests += family
    return summary, tests


COLUMNS = [("Context Recall", "ctx_recall", "%"), ("Context Precision", "ctx_precision", "%"), ("F1", "f1", "x"),
           ("Answer Recall", "answer_recall", "%"), ("Faithfulness (n)", None, ""), ("False Refusal", "false_refusal", "%"),
           ("Negative Rejection", "negative_rejection", "%"), ("p95 (s)", "p95_seconds", "s"),
           ("USD/câu", "cost_usd_per_q", "$")]


def markdown(summary: list[dict], mode: str) -> str:
    fmt = {"%": lambda v: f"{v:.1%}", "x": lambda v: f"{v:.3f}", "s": lambda v: f"{v:.2f}", "$": lambda v: f"{v:.6f}"}
    lines = []
    if mode == "mock":
        lines += ["> **BACKEND GIẢ - chỉ kiểm runner, không phải kết quả.**", ""]
    for ds in dict.fromkeys(s["dataset"] for s in summary):
        lines += [f"## {ds}", "", "| Cấu hình | " + " | ".join(c[0] for c in COLUMNS) + " | Lỗi |",
                  "|" + "---|" * (len(COLUMNS) + 2)]
        by = {s["config"]: s for s in summary if s["dataset"] == ds}
        for code in CONFIGS:
            s = by.get(code)
            if not s and CONFIGS[code].get("extra"):
                continue
            cells = ["chưa đo" if not s or not key or s[key] is None else fmt[kind](s[key])
                     for _, key, kind in COLUMNS]
            lines.append(f"| {code} | " + " | ".join(cells) + f" | {s['errors'] if s else '-'} |")
        lines += ["", "- Context Recall/Precision tính trên đoạn của retrieval-test sau cổng (kiểm với đoạn thực sự "
                  "vào prompt bằng audit_context.py). USD/câu gồm chat, embedding câu hỏi và gợi ý khi từ chối; "
                  "'chưa đo' khi thiếu một phần (xem cost_chat_usd_per_q trong summary.csv). Không gồm retrieval-test "
                  "của đánh giá.", ""]
    return "\n".join(lines) + "\n"


def cost_row(record: dict, row: dict, costs: dict) -> dict:
    """Thêm cost_embed_usd, cost_suggestion_usd: từ lời gọi đã lưu trong bản ghi, lượt cũ lấy từ call_costs.json."""
    embed, suggestion = turn_costs(record)
    old = costs.get(f"{row['dataset']}|{row['config']}|{row['qid']}", {})
    row["cost_embed_usd"] = old.get("embed") if embed is None else embed
    row["cost_suggestion_usd"] = old.get("suggestion") if suggestion is None else suggestion
    return row


def read_costs(folder: pathlib.Path) -> dict:
    file = folder / "call_costs.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


def write_outputs(out: pathlib.Path, mode: str, info: dict) -> None:
    with (out / "raw.jsonl").open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    costs = read_costs(out)
    rows = [cost_row(r, process(r), costs) for r in records]
    if not rows:
        return
    summary, tests = summarise(rows)
    secondary = rag_secondary.summarise(rows)
    for name, data in (("per_question.csv", rows), ("summary.csv", summary), ("tests.csv", tests),
                       ("secondary.csv", secondary)):
        if data:
            e.write_csv(out / name, data)
    text = markdown(summary, mode) + (rag_secondary.markdown(secondary) if secondary else "")
    (out / "tables.md").write_text(text, encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def load_sample(path: str, which: str) -> tuple[dict[str, set], str]:
    """({bộ: qid}, SHA-256 của tệp đã đổi về xuống dòng LF) để đối chiếu với bản đăng ký trước."""
    data = pathlib.Path(path).read_bytes().replace(b"\r\n", b"\n")
    body = json.loads(data)
    key = "smoke" if which == "smoke" else "qids"
    return {ds: set(v[key]) for ds, v in body["datasets"].items()}, hashlib.sha256(data).hexdigest()


def pick(questions: list[dict], only: dict | None, dataset: str) -> list[dict]:
    if only is None:
        return questions
    chosen = [q for q in questions if q["qid"] in only.get(dataset, ())]
    if len(chosen) != len(only.get(dataset, ())):
        raise Stop(f"{dataset}: mẫu có {len(only.get(dataset, ()))} qid, dữ liệu chỉ khớp {len(chosen)}")
    return chosen


def count(manifest: dict, datasets: list[str], codes: list[str], max_q: int | None, only: dict | None = None) -> dict:
    out = {"chat_calls": 0, "retrieval_tests_min": 0, "retrieval_tests": 0, "skipped": [], "too_long_questions": 0,
           "max_usd": 0.0}
    for ds in datasets:
        spec = manifest["datasets"][ds]
        questions = pick(load_dataset(spec)["questions"], only, ds)[:max_q]
        long_q = sum(question_too_long(q["question"]) for q in questions)
        out["too_long_questions"] += long_q
        for code in codes:
            if rag_config_for(manifest, ds, code) is None or code not in spec["agents"]:
                out["skipped"].append(f"{ds}:{code}")
                continue
            out["chat_calls"] += len(questions) - long_q
            config = rag_config_for(manifest, ds, code)
            out["max_usd"] += sum(turn_ceiling_usd(config, q["question"]) + 2 * embed_ceiling_usd(q["question"])
                                  for q in questions if not question_too_long(q["question"]))
            out["retrieval_tests_min"] += len(questions) - long_q
            out["retrieval_tests"] += 2 * (len(questions) - long_q)
    out["max_usd"] = round(out["max_usd"], 4)
    out["embedding_calls_max"] = out["retrieval_tests"] + out["chat_calls"]    # mỗi lần thử và mỗi chat embed lại
    out["suggestion_calls_max"] = out["chat_calls"]    # một lời gọi gợi ý khi từ chối, đã gộp trong max_usd
    out["note"] = ("max_usd là trần xấu nhất (byte làm trần token, mọi câu dùng hết 1.024 token ra và bị từ chối); "
                   "chi phí thật đo sau 5 câu mỗi bộ. Chưa gồm embedding lúc nạp kho.")
    return out


def check_limits(ap, args) -> None:
    """--mode real: trần phải là số dương hữu hạn. 0, số âm, NaN, infinity đều bị từ chối (NaN so sánh luôn sai nên
    thành không có trần)."""
    if not args.confirm_cost or args.max_calls is None or args.max_usd is None:
        ap.error("--mode real cần --confirm-cost, --max-calls và --max-usd")
    if args.max_calls <= 0:
        ap.error("--max-calls phải là số nguyên dương")
    if not (math.isfinite(args.max_usd) and args.max_usd > 0):
        ap.error("--max-usd phải là số dương hữu hạn")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["count", "offline", "mock", "real"], required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=DEFAULT_CODES)
    ap.add_argument("--max-q", type=int)
    ap.add_argument("--sample", help="tệp qid đã khóa (make_dev_sample.py)")
    ap.add_argument("--sample-set", choices=["smoke", "all"], default="all")
    ap.add_argument("--question-mode", choices=["original", "title+question"],
                    help="ghi đè question_mode của Qasper (chẩn đoán trên dev)")
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--max-usd", type=float)
    ap.add_argument("--confirm-cost", action="store_true", help="đã được Hùng duyệt chi phí (D1)")
    ap.add_argument("--retry-errors", action="store_true", help="gửi lại các câu đã lỗi (có thể tốn thêm tiền)")
    ap.add_argument("--provider", choices=["openai", "fake"],
                    help="bắt buộc ở --mode real: nhà cung cấp mà LiteLLM của backend đang trỏ tới")
    ap.add_argument("--call-log", help="bắt buộc ở --mode real: tệp EVAL_CALL_LOG của LiteLLM, đường dẫn trên máy host")
    ap.add_argument("--usage-db", help="tên container postgres để đọc token và chi phí, vd. conduit-postgres")
    ap.add_argument("--store", default=str(e.HERE / "cache" / "product-eval.sqlite"))
    ap.add_argument("--out")
    cache = ap.add_mutually_exclusive_group()
    cache.add_argument("--replay-version", help="đọc lại cache của phiên bản mã này, chặn mọi lượt gọi có phí")
    cache.add_argument("--refresh", action="store_true", help="đo lại câu đã có trong cache K3 (tốn embedding)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    if args.mode == "offline":
        if not args.out:
            ap.error("--mode offline cần --out của lần chạy trước")
        out = pathlib.Path(args.out)
        info_file = out / "run_info.json"
        info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
        write_outputs(out, info.get("mode", "offline"), info)
        print("->", out)
        return
    if not args.manifest:
        ap.error("cần --manifest")
    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    datasets = args.datasets or list(manifest["datasets"])
    if args.question_mode and "qasper" in manifest["datasets"]:
        manifest["datasets"]["qasper"]["question_mode"] = args.question_mode
    only, sample_sha = load_sample(args.sample, args.sample_set) if args.sample else (None, None)
    if args.mode == "count":
        print(json.dumps(count(manifest, datasets, args.configs, args.max_q, only), ensure_ascii=False, indent=1))
        return
    if args.mode == "real":
        check_limits(ap, args)
        if not args.provider or not args.usage_db:
            ap.error("--mode real cần --provider và --usage-db (kiểm token và chi phí từng lượt)")
        if not args.call_log:
            ap.error("--mode real cần --call-log (đối soát từng lượt với lời gọi thực)")
        backend = HttpBackend(manifest.get("api", DEFAULT_API), args.usage_db)
        store = Store(args.store, args.refresh)
        try:
            bind_provider(store, args.provider, bool(args.replay_version))
        except Stop as exc:
            ap.error(str(exc))
    else:
        backend = MockBackend(manifest, {ds: load_dataset(manifest["datasets"][ds]) for ds in datasets})
        store = Store(":memory:")
    guard = Guard(10 ** 9 if args.max_calls is None else args.max_calls,
                  float("inf") if args.max_usd is None else args.max_usd, store)
    guard.verify_usage = args.mode == "real"
    guard.call_log = CallLog(args.call_log) if args.mode == "real" else None
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = pathlib.Path(args.out) if args.out else e.HERE / "results" / f"rag-product-{args.mode}-{stamp}"
    if (out / "raw.jsonl").exists() and args.mode == "real":
        out = out.with_name(out.name + "-" + stamp)     # không ghi đè kết quả cũ; câu đã hỏi vẫn lấy từ store
    out.mkdir(parents=True, exist_ok=True)
    stopped = run(manifest, datasets, args.configs, backend, store, guard, out / "raw.jsonl", args.retry_errors,
                  args.max_q, args.replay_version, only)
    info = {"mode": args.mode, "timestamp": stamp, "manifest": manifest, "datasets": datasets, "configs": args.configs,
            "code_version": args.replay_version or code_version(), "chat_calls": guard.calls, "usd_estimate": round(guard.usd, 4),
            "retrieval_tests": guard.retrievals, "provider": args.provider,
            "stopped": stopped, "sample_sha256": sample_sha, "sample_set": args.sample_set if args.sample else None}
    write_outputs(out, args.mode, info)
    print(json.dumps({"chat_calls": guard.calls, "stopped": stopped}, ensure_ascii=False), "->", out)


if __name__ == "__main__":
    main()
