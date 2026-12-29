#!/usr/bin/env python3
"""Подставной сервер моделей для тестов: OpenAI Chat Completions и Anthropic Messages, оба потоком.

Сценарий — JSON {"responses": [...]}; ответы отдаются по порядку, по одному на каждый POST.
Поля ответа:
  text         текст ассистента (для OpenAI уходит в delta.content как есть, включая <tool_call>)
  reasoning    размышления (delta.reasoning_content / блок thinking)
  tool_calls   [{"name": ..., "arguments": {...}}] — нативные вызовы
  status/body  вернуть ошибку HTTP вместо потока
  hang_ms      молчать столько миллисекунд, прежде чем отвечать
  stall_after  отдать столько событий потока и замолчать на stall_ms миллисекунд, затем оборвать
  chunk        размер кусочка текста в символах (по умолчанию 5)
  delay_ms     пауза между кусочками
  stop         причина остановки (по умолчанию stop / tool_calls)
Все запросы пишутся в журнал (--log) по одному JSON в строке.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"responses": [], "next": 0, "log": None, "lock": threading.Lock()}


def pieces(text, n):
    return [text[i:i + n] for i in range(0, len(text), n)] or []


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _record(self, body):
        with STATE["lock"]:
            if STATE["log"]:
                with open(STATE["log"], "a", encoding="utf-8") as f:
                    f.write(json.dumps({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                        "body": body}, ensure_ascii=False) + "\n")

    def _next(self):
        with STATE["lock"]:
            i = STATE["next"]
            STATE["next"] += 1
        if i >= len(STATE["responses"]):
            return {"text": "(сценарий закончился)"}
        return STATE["responses"][i]

    def _send_json(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.endswith("/models"):
            self._send_json(200, {"object": "list", "data": [{"id": "mock-model"}, {"id": "mock-small"}]})
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    # Тело отдаётся chunked-кодированием, нарезанным на неровные куски: границы режут
    # и строки SSE, и многобайтные символы.
    def _stream(self, events, delay, stall_after=0, stall_ms=0):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        sizes = [7, 1, 13, 3, 29, 2, 64]
        k = 0
        try:
            for num, ev in enumerate(events):
                if stall_after and num == stall_after:   # сервер замолчал посреди ответа
                    time.sleep(stall_ms / 1000.0)
                    return
                data = ev.encode("utf-8")
                pos = 0
                while pos < len(data):
                    n = sizes[k % len(sizes)]
                    k += 1
                    part = data[pos:pos + n]
                    pos += n
                    self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
                    self.wfile.flush()
                if delay:
                    time.sleep(delay)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n).decode("utf-8", "replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"_raw": raw}
        self._record(body)
        r = self._next()
        if r.get("hang_ms"):                 # сервер принял запрос и молчит
            time.sleep(r["hang_ms"] / 1000.0)
        if r.get("status", 200) != 200:
            self._send_json(r["status"], r.get("body", {"error": {"message": "mock error"}}))
            return
        delay = r.get("delay_ms", 0) / 1000.0
        chunk = r.get("chunk", 5)
        if self.path.endswith("/messages"):
            self._stream(self._anthropic(r, chunk), delay, r.get("stall_after", 0), r.get("stall_ms", 0))
        else:
            self._stream(self._openai(r, chunk), delay, r.get("stall_after", 0), r.get("stall_ms", 0))

    def _openai(self, r, chunk):
        def ev(delta, finish=None, usage=None):
            o = {"id": "chatcmpl-mock", "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                o["usage"] = usage
            return "data: " + json.dumps(o, ensure_ascii=False) + "\n\n"
        out = [ev({"role": "assistant", "content": ""})]
        for p in pieces(r.get("reasoning", ""), chunk):
            out.append(ev({"reasoning_content": p}))
        for p in pieces(r.get("text", ""), chunk):
            out.append(ev({"content": p}))
        calls = r.get("tool_calls", [])
        for i, c in enumerate(calls):
            args = json.dumps(c["arguments"], ensure_ascii=False)
            out.append(ev({"tool_calls": [{"index": i, "id": "call_m%d" % i, "type": "function",
                                           "function": {"name": c["name"], "arguments": ""}}]}))
            for p in pieces(args, 9):
                out.append(ev({"tool_calls": [{"index": i, "function": {"arguments": p}}]}))
        usage = r.get("usage", {"prompt_tokens": 100, "completion_tokens": 20,
                                "prompt_tokens_details": {"cached_tokens": 60}})
        out.append(ev({}, r.get("stop", "tool_calls" if calls else "stop")))
        out.append("data: " + json.dumps({"id": "chatcmpl-mock", "choices": [], "usage": usage}) + "\n\n")
        out.append("data: [DONE]\n\n")
        return out

    def _anthropic(self, r, chunk):
        def ev(name, obj):
            obj = dict(obj)
            obj["type"] = name
            return "event: %s\ndata: %s\n\n" % (name, json.dumps(obj, ensure_ascii=False))
        usage = r.get("usage", {"input_tokens": 40, "cache_read_input_tokens": 60, "cache_creation_input_tokens": 0})
        out = [ev("message_start", {"message": {"id": "msg_mock", "type": "message", "role": "assistant",
                                                  "content": [], "usage": usage}})]
        idx = 0
        if r.get("reasoning"):
            out.append(ev("content_block_start", {"index": idx, "content_block": {"type": "thinking", "thinking": ""}}))
            for p in pieces(r["reasoning"], chunk):
                out.append(ev("content_block_delta", {"index": idx, "delta": {"type": "thinking_delta", "thinking": p}}))
            out.append(ev("content_block_delta", {"index": idx, "delta": {"type": "signature_delta", "signature": "SIG123"}}))
            out.append(ev("content_block_stop", {"index": idx}))
            idx += 1
        if r.get("text"):
            out.append(ev("content_block_start", {"index": idx, "content_block": {"type": "text", "text": ""}}))
            out.append("event: ping\ndata: {\"type\": \"ping\"}\n\n")
            for p in pieces(r["text"], chunk):
                out.append(ev("content_block_delta", {"index": idx, "delta": {"type": "text_delta", "text": p}}))
            out.append(ev("content_block_stop", {"index": idx}))
            idx += 1
        calls = r.get("tool_calls", [])
        for i, c in enumerate(calls):
            out.append(ev("content_block_start", {"index": idx, "content_block": {
                "type": "tool_use", "id": "toolu_m%d" % i, "name": c["name"], "input": {}}}))
            for p in pieces(json.dumps(c["arguments"], ensure_ascii=False), 9):
                out.append(ev("content_block_delta", {"index": idx, "delta": {"type": "input_json_delta", "partial_json": p}}))
            out.append(ev("content_block_stop", {"index": idx}))
            idx += 1
        stop = r.get("stop", "tool_use" if calls else "end_turn")
        out.append(ev("message_delta", {"delta": {"stop_reason": stop}, "usage": {"output_tokens": 20}}))
        out.append(ev("message_stop", {}))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--log")
    a = ap.parse_args()
    with open(a.scenario, encoding="utf-8") as f:
        STATE["responses"] = json.load(f)["responses"]
    STATE["log"] = a.log
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(srv.server_address[1], flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
