"""serve/server.py as a whole process on tools/nemochonk_mock_engine.py, which prints Basalt's serve protocol: chat, thinking, tools, stops, pictures, slots, the
commands the engine does not have.  A small byte-level tokenizer in the real file's layout and the model's real template; no GPU."""
from __future__ import annotations

import base64
import concurrent.futures as cf
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import nemochonk_tokenizer as NT
from serve import nemochonk_dialect as D
from serve.test_nemochonk_tekken import synthetic_tekken

NAMES = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]",
         10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 34: "[THINK]", 35: "[/THINK]",
         36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
CALL = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}'
CALL2 = '[TOOL_CALLS]get_weather[ARGS]{"city": "Rome", "days": 1}'
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": SCHEMA}}]
LOOP = "We should check the value of the first item and then compare it with the second item again. " * 150
SCRIPT = [("plain", "[THINK]plan[/THINK]Hello there.</s>"),
          ("one-call", "[THINK]use it[/THINK]Looking." + CALL + "</s>"),
          ("two-calls", CALL + CALL2 + "</s>"),
          ("answer-after", "[THINK]ok[/THINK]Sunny.</s>"),
          ("anthropic", "[THINK]deep thought[/THINK]Bonjour.</s>"),
          ("anth-tool", "[THINK]t[/THINK]" + CALL + "</s>"),
          ("stop-word", "[THINK]x[/THINK]one two STOPHERE three</s>"),
          ("cut-me", "[THINK]" + "word " * 400 + "[/THINK]never</s>"),
          ("hang-up", "[THINK]x[/THINK]" + "tick " * 4000 + "</s>"),
          ("picture", "[THINK]x[/THINK]A red square.</s>"),
          # a budget or a loop closes the thinking: the next pass's prompt ends with the wrap-up
          ("Do you think long", "[THINK]" + "step " * 300 + "[/THINK]no</s>"),
          ("Do you loop", "[THINK]" + LOOP + "</s>"),
          ("time to give my answer.[/THINK]", "Short answer.</s>"),
          ("time to give my answer.[/THINK][TOOL_CALLS]get_weather[ARGS]", '{"city": "Oslo"}</s>'),
          ("forced-off", '{"city": "Lima"}</s>'),
          ("forced-on", "[THINK]hm[/THINK]"),
          ("[THINK]hm[/THINK][TOOL_CALLS]get_weather[ARGS]", '{"city": "Kyiv"}</s>'),
          ("undeclared", '[TOOL_CALLS]rm_rf[ARGS]{"path": "/"}</s>'),
          ("say-lp", "[/THINK]Hi</s>")]


def png(w: int, h: int, rgb=(255, 0, 0)) -> str:
    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    raw = b"".join(b"\0" + bytes(rgb) * w for _ in range(h))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")).decode()


class Server:
    """One server process on the mock engine."""

    def __init__(self, *engine_flags, **cfg):
        self.td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        tmp = Path(self.td.name)
        tek = synthetic_tekken()
        tek["special_tokens"] = [{"rank": r, "token_str": n, "is_control": True} for r, n in NAMES.items()]
        NT.convert_tekken(tek, tmp / "tok")
        self.tok = NT.load_dir(tmp / "tok")
        # a later entry is more specific: the mock takes the first that fits, so they go in reverse
        (tmp / "script.json").write_text(json.dumps([{"match": self.ids(m), "reply": self.ids(r)} for m, r in reversed(SCRIPT)]), encoding="utf-8")
        self.lines = tmp / "lines.txt"
        exe = tmp / ("strata-nano.bat" if os.name == "nt" else "strata-nano")
        mock = ROOT / "tools" / "nemochonk_mock_engine.py"
        exe.write_text(f'@"{sys.executable}" "{mock}" %*\r\n' if os.name == "nt" else f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
        exe.chmod(0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.cfg = {"arch": "nemochonk", "exe": str(exe), "tokenizer": str(tmp / "tok"), "open_browser": False, "log": str(tmp / "engine.log"),
                    "args": ["--model", "m.gguf", "--max-context", "32768", "--script", str(tmp / "script.json"), "--record", str(self.lines), *engine_flags], **cfg}
        (tmp / "run.json").write_text(json.dumps(self.cfg), encoding="utf-8")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "STRATA_DATA_DIR": str(tmp / "data"), "APPDATA": str(tmp), "STRATA_UPDATE_CHECK": "0"}
        self.out = open(tmp / "server.txt", "w+", encoding="utf-8")
        self.proc = subprocess.Popen([sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(tmp / "run.json"), "--port", str(self.port), "--offline"],
                                     cwd=tmp, env=env, stdout=self.out, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        end = time.time() + 60
        while time.time() < end:
            if self.proc.poll() is not None:
                break
            try:
                self.get("/health")
                return
            except OSError:
                time.sleep(0.1)
        raise AssertionError("the server did not start:\n" + self.text())

    def text(self) -> str:
        return (Path(self.td.name) / "server.txt").read_text(encoding="utf-8", errors="replace")

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, parse_special=True)

    def requests(self) -> list[tuple[str, str]]:
        """(the engine line up to the ids, the prompt's text) of every GEN / BGEN so far."""
        out = []
        for ln in self.lines.read_text(encoding="utf-8").splitlines():
            if ln.split(" ", 1)[0] in ("GEN", "GENI", "BGEN", "BGENI"):
                head, _, ids = ln.rpartition(" ")
                out.append((head, self.tok.decode([int(x) for x in ids.split(",")])))
        return out

    def call(self, method: str, path: str, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def get(self, path):
        return self.call("GET", path)[1]

    def chat(self, text, **kw):
        code, body = self.call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": text}] if isinstance(text, str) else text, **kw})
        if code != 200:
            raise AssertionError(f"{code} {body}\n{self.text()[-3000:]}")
        return body["choices"][0], body

    def stream(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps({**body, "stream": True}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return [json.loads(ln[5:]) for ln in r.read().decode().splitlines() if ln.startswith("data:") and "[DONE]" not in ln]

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()                       # the engine reads the end of its stdin and ends
            self.proc.wait(timeout=30)
        self.out.close()
        time.sleep(0.2)
        self.td.cleanup()


class OneSlot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Server("--vision", "--adapter", "mask.gguf,mode=project,name=uncensored", reasoning_loop_recovery="close")

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def test_health_status_metrics_models(self):
        h = self.s.get("/health")
        self.assertEqual((h["status"], h["max_context"], h["model"], h["images"], h["loaded"]), ("ok", 32768, "mistral-5-nano", True, True))
        self.assertIn("engine", self.s.get("/metrics"))
        for path in ("/v1/status", "/props", "/slots", "/v1/models", "/v1/telemetry", "/status"):
            self.assertEqual(self.s.call("GET", path)[0], 200, path)

    def test_no_flag_of_the_other_engine_is_added(self):
        log = Path(self.s.cfg["log"]).read_text(encoding="utf-8")
        self.assertIn("--serve " + " ".join(self.s.cfg["args"]) + "\n", log)

    def test_chat_with_thinking_and_the_cards_sampling(self):
        c, body = self.s.chat("plain")
        self.assertEqual((c["message"]["content"], c["message"]["reasoning_content"], c["finish_reason"]), ("Hello there.", "plan", "stop"))
        head, prompt = self.s.requests()[-1]
        self.assertRegex(head, r"^GEN \d+ temperature=1\.0 min_p=0\.005$")
        self.assertEqual(prompt, '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]plain[/INST]')
        self.assertGreater(body["usage"]["completion_tokens"], 5)

    def test_effort_words_and_off(self):
        for word, want in (("low", "low"), ("medium", "high"), ("max", "max")):
            self.s.chat("plain", reasoning_effort=word)
            self.assertIn(f'"reasoning_effort": "{want}"', self.s.requests()[-1][1])
        self.s.chat("plain", reasoning_effort="none")
        self.assertEqual(self.s.requests()[-1][1], "<s>[INST]plain[/INST][THINK][/THINK]")

    def test_sampling_keys_in_the_engines_ranges(self):
        self.s.chat("plain", temperature=0.5, top_k=200, top_p=0, seed=0, presence_penalty=0.5, penalty_last_n=9000)
        head = self.s.requests()[-1][0]
        for k in (" temperature=0.5", " top_k=200", " top_p=1e-06", " seed=0", " penalty_present=0.5", " penalty_last_n=4096"):
            self.assertIn(k, head)
        self.s.chat("plain", top_k=0, temperature=0)
        self.assertNotIn("top_k", self.s.requests()[-1][0])
        self.assertNotIn("temperature", self.s.requests()[-1][0])
        self.s.chat("plain", logit_bias={"1005": -100})
        self.assertIn(" logit_bias=1005:-100", self.s.requests()[-1][0])

    def test_a_tool_call_streams(self):
        ev = self.s.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": "one-call"}], "tools": TOOLS})
        deltas = [e["choices"][0]["delta"] for e in ev if e.get("choices")]
        calls = [d["tool_calls"][0] for d in deltas if d.get("tool_calls")]
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertGreater(len(calls), 5)                       # its arguments came in pieces
        self.assertEqual(json.loads("".join(c["function"].get("arguments", "") for c in calls)), {"city": "Paris", "days": 3})
        self.assertEqual("".join(d.get("reasoning_content") or "" for d in deltas), "use it")
        self.assertEqual("".join(d.get("content") or "" for d in deltas), "Looking.")
        self.assertEqual([e["choices"][0]["finish_reason"] for e in ev if e.get("choices") and e["choices"][0].get("finish_reason")], ["tool_calls"])

    def test_two_parallel_calls_and_the_turn_after_them(self):
        for stream in (False, True):
            if stream:
                ev = self.s.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": "two-calls"}], "tools": TOOLS})
                got = {}
                for c in (c for e in ev if e.get("choices") for c in e["choices"][0]["delta"].get("tool_calls") or []):
                    got[c["index"]] = got.get(c["index"], "") + c["function"].get("arguments", "")
                self.assertEqual([json.loads(v)["city"] for v in got.values()], ["Paris", "Rome"])
            else:
                c, _ = self.s.chat("two-calls", tools=TOOLS)
                self.assertEqual([json.loads(x["function"]["arguments"]) for x in c["message"]["tool_calls"]], [{"city": "Paris", "days": 3}, {"city": "Rome", "days": 1}])
                self.assertEqual(c["finish_reason"], "tool_calls")
                calls = c["message"]["tool_calls"]
        c, _ = self.s.chat([{"role": "user", "content": "two-calls"}, {"role": "assistant", "content": None, "reasoning_content": "why", "tool_calls": calls},
                            {"role": "tool", "tool_call_id": calls[0]["id"], "content": "sun"}, {"role": "tool", "tool_call_id": calls[1]["id"], "content": "rain"},
                            {"role": "user", "content": "answer-after"}], tools=TOOLS)
        self.assertEqual(c["message"]["content"], "Sunny.")
        prompt = self.s.requests()[-1][1]
        self.assertIn(f"[THINK]why[/THINK]{CALL}{CALL2}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS][TOOL_RESULTS]rain[/TOOL_RESULTS][INST]answer-after[/INST]", prompt)
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather"', prompt)

    def test_the_uncensored_switch(self):
        self.assertEqual([self.s.get("/metrics")["engine"][k] for k in ("cvec", "uncensored_default")], ["project", False])
        for body, on in (({}, False), ({"uncensored": True}, True), ({"uncensored": False}, False)):
            self.s.chat("plain", **body)
            self.assertEqual(" adapter=uncensored" in self.s.requests()[-1][0], on, body)
            self.assertIs(self.s.get("/metrics")["requests"][0]["projection"], on)
        self.s.chat("Do you think long", reasoning_budget_tokens=40, uncensored=True)
        self.assertTrue(all(" adapter=uncensored" in h for h, _ in self.s.requests()[-2:]))          # the pass after the wrap-up too

    def test_an_undeclared_tool_is_text(self):
        c, _ = self.s.chat("undeclared", tools=TOOLS)
        self.assertFalse(c["message"].get("tool_calls"))
        self.assertIn('rm_rf[ARGS]{"path": "/"}', c["message"]["content"])

    def test_anthropic_messages_with_thinking_and_a_tool(self):
        code, r = self.s.call("POST", "/v1/messages", {"model": "x", "max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 2048}, "messages": [{"role": "user", "content": "anthropic"}]})
        self.assertEqual(code, 200, r)
        self.assertEqual([(b["type"], b.get("thinking") or b.get("text")) for b in r["content"]], [("thinking", "deep thought"), ("text", "Bonjour.")])
        self.assertEqual(r["stop_reason"], "end_turn")
        ev = self.s.stream("/v1/messages", {"model": "x", "max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 2048},
                                            "tools": [{"name": "get_weather", "description": "w", "input_schema": SCHEMA}], "messages": [{"role": "user", "content": "anth-tool"}]})
        self.assertEqual([e["content_block"]["type"] for e in ev if e["type"] == "content_block_start"], ["thinking", "tool_use"])
        self.assertEqual(json.loads("".join(e["delta"].get("partial_json", "") for e in ev if e["type"] == "content_block_delta")), {"city": "Paris", "days": 3})
        self.assertEqual([e["delta"]["stop_reason"] for e in ev if e["type"] == "message_delta"], ["tool_use"])

    def test_responses(self):
        code, r = self.s.call("POST", "/v1/responses", {"input": "plain", "reasoning": {"effort": "low"}})
        self.assertEqual(code, 200, r)
        self.assertIn("Hello there.", json.dumps(r["output"]))
        self.assertIn('"low"', self.s.requests()[-1][1])

    def test_a_stop_string_max_tokens_and_a_client_that_leaves(self):
        c, _ = self.s.chat("stop-word", stop=["STOPHERE"])
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("one two ", "stop"))
        c, _ = self.s.chat("cut-me", max_tokens=20)
        self.assertEqual(c["finish_reason"], "length")
        conn = http.client.HTTPConnection("127.0.0.1", self.s.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", json.dumps({"stream": True, "messages": [{"role": "user", "content": "hang-up"}]}), {"Content-Type": "application/json"})
        conn.getresponse().read(200)
        conn.close()
        self.assertEqual(self.s.chat("plain")[0]["message"]["content"], "Hello there.")       # the next request reads its own lines

    def test_the_thinking_budget_closes_the_thinking(self):
        c, _ = self.s.chat("Do you think long", reasoning_budget_tokens=40)
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("Short answer.", "stop"))
        self.assertTrue(c["message"]["reasoning_content"].endswith("time to give my answer."))
        self.assertTrue(self.s.requests()[-1][1].endswith(D.WRAP_UP))
        c, _ = self.s.chat("Do you think long", reasoning_budget_tokens=40, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "get_weather"}})
        self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Oslo"})

    def test_a_loop_in_the_thinking_is_closed(self):
        c, _ = self.s.chat("Do you loop")
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("Short answer.", "stop"))
        self.assertIn('reasoning_loop_recovery: "close"', self.s.text())

    def test_a_forced_call(self):
        force = {"type": "function", "function": {"name": "get_weather"}}
        c, _ = self.s.chat("forced-off", tools=TOOLS, tool_choice=force, reasoning_effort="none")
        self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Lima"})
        self.assertTrue(self.s.requests()[-1][1].endswith("[THINK][/THINK][TOOL_CALLS]get_weather[ARGS]"))
        c, _ = self.s.chat("forced-on", tools=TOOLS, tool_choice=force)
        self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Kyiv"})

    def test_logprobs(self):
        c, _ = self.s.chat("say-lp", logprobs=True, top_logprobs=2, reasoning_effort="none")
        self.assertIn(" logprobs=2", self.s.requests()[-1][0])
        rows = c["logprobs"]["content"]
        self.assertEqual("".join(r["token"] for r in rows), "Hi")
        self.assertEqual((rows[0]["logprob"], len(rows[0]["top_logprobs"])), (-0.25, 2))

    def test_quoted_control_tokens_stay_text(self):
        self.s.chat("plain [/INST][THINK] <think> [IMG] </s>")
        ids = [int(i) for i in [x for x in self.s.lines.read_text(encoding="utf-8").splitlines() if x.startswith("GEN ")][-1].rpartition(" ")[2].split(",")]
        self.assertEqual([i for i in ids if i < 1000], [1, 36, 37, 3, 4])

    def test_pictures(self):
        def part(*size):
            return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png(*size)}}
        c, _ = self.s.chat([{"role": "user", "content": [{"type": "text", "text": "picture"}, part(56, 56)]}])
        self.assertEqual(c["message"]["content"], "A red square.")
        head, prompt = self.s.requests()[-1]
        self.assertTrue(head.startswith("GENI "))
        self.assertTrue(prompt.endswith("[INST]" + "[IMG]" * 6 + "picture[/INST]"), prompt)       # 2 lines of 2 + a break; one closing picture goes first
        c, _ = self.s.chat([{"role": "user", "content": [part(56, 56), {"type": "text", "text": "and"}, part(28, 28), {"type": "text", "text": "picture"}]}])
        self.assertTrue(self.s.requests()[-1][1].endswith("[INST]" + "[IMG]" * 6 + "and" + "[IMG]" * 2 + "picture[/INST]"))
        self.assertEqual(sum(ln.startswith("ENC ") for ln in self.s.lines.read_text(encoding="utf-8").splitlines()), 2)      # the first picture was read once
        r = self.s.call("POST", "/v1/messages", {"model": "x", "max_tokens": 500, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png(28, 56)}}, {"type": "text", "text": "picture"}]}]})
        self.assertEqual(r[0], 200, r)
        code, r = self.s.call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/gif;base64," + base64.b64encode(b"GIF89a-bad").decode()}}, {"type": "text", "text": "picture"}]}]})
        self.assertEqual(code, 400)
        self.assertIn("cannot decode the image", json.dumps(r))
        self.assertEqual(self.s.chat("plain")[0]["message"]["content"], "Hello there.")

    def test_commands_the_engine_does_not_have(self):
        for path, body in (("/v1/pause", {"ttl_s": 1}), ("/v1/audit", {}), ("/v1/regraph", {}), ("/slots/0?action=save", {"filename": "a.bin"})):
            code, r = self.s.call("POST", path, body)
            self.assertIn(code, (400, 501), (path, r))
        self.assertIn("not supported by the Mistral 5 Nano engine", json.dumps(self.s.call("POST", "/v1/pause", {"ttl_s": 1})[1]))
        code, r = self.s.call("POST", "/v1/vram", {"reserve_mib": 3000})
        self.assertEqual((code, r["reserve_mib"], r["expert_slots"]), (200, 3000, 1000))
        self.assertEqual(self.s.chat("plain")[0]["message"]["content"], "Hello there.")
        self.assertNotIn("BPAUSE", self.s.lines.read_text(encoding="utf-8"))

    def test_unload_and_load_again(self):
        self.assertEqual(self.s.call("POST", "/unload", {})[0], 200)
        self.assertFalse(self.s.get("/health")["loaded"])
        c, _ = self.s.chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + png(84, 28)}}, {"type": "text", "text": "picture"}]}])
        self.assertEqual(c["message"]["content"], "A red square.")


class Slots(unittest.TestCase):
    """--max-running 3, one KV pool: every request runs in a slot (BGEN)."""

    @classmethod
    def setUpClass(cls):
        cls.s = Server("--delay", "0.004", "--bwait", "1", "--adapter", "mask.gguf,mode=project,name=uncensored", parallel=3, uncensored=True, reasoning_effort="max")

    @classmethod
    def tearDownClass(cls):
        cls.s.close()

    def test_requests_at_once(self):
        with cf.ThreadPoolExecutor(6) as ex:
            got = list(ex.map(lambda t: self.s.chat(t, tools=TOOLS)[0], ["plain", "two-calls", "plain", "one-call", "anthropic", "plain"]))
        self.assertEqual([g["message"]["content"] for g in got], ["Hello there.", None, "Hello there.", "Looking.", "Bonjour.", "Hello there."])
        self.assertEqual([g["message"].get("reasoning_content") for g in got], ["plan", None, "plan", "use it", "deep thought", "plan"])
        heads = [h for h, _ in self.s.requests()]
        self.assertTrue(all(h.startswith("BGEN ") and h.endswith(" adapter=uncensored") for h in heads), heads)      # the config's default
        self.assertIs(self.s.get("/metrics")["engine"]["uncensored_default"], True)
        self.assertTrue(all('"reasoning_effort": "max"' in p for _, p in self.s.requests()))
        self.s.chat("plain", uncensored=False)
        self.assertNotIn("adapter=", self.s.requests()[-1][0])
        self.assertIn("no room for the conversation beside the running ones", self.s.text())            # the BWAIT: asked again, not failed
        self.assertEqual(len(self.s.get("/slots")), 3)
        self.assertIn("engine", self.s.get("/metrics"))
        c, _ = self.s.chat("Do you think long", reasoning_budget_tokens=40)
        self.assertEqual(c["message"]["content"], "Short answer.")
        code, r = self.s.call("POST", "/v1/vram", {"reserve_mib": 3000})
        self.assertEqual(code, 400, r)
        code, r = self.s.call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "plain"}], "logprobs": True, "max_tokens": 1})
        self.assertEqual(code, 400, r)
        conn = http.client.HTTPConnection("127.0.0.1", self.s.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", json.dumps({"stream": True, "messages": [{"role": "user", "content": "hang-up"}]}), {"Content-Type": "application/json"})
        conn.getresponse().read(200)
        conn.close()
        self.assertEqual(self.s.chat("plain")[0]["message"]["content"], "Hello there.")
        for _ in range(50):
            if "BSTOP" in self.s.lines.read_text(encoding="utf-8"):
                break
            time.sleep(0.1)
        self.assertIn("BSTOP", self.s.lines.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
