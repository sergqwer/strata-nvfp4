"""serve/test_qwen4_thinkfix.py - the Qwen4 thinking fix (2026-12-06).

Qwen4-35B-A3B at xhigh, asked by Claude Code for a big one-file build, drafted the whole program inside its reasoning and wrote a
stop id (<|endoftext|>) mid-word after 20-48K tokens: the reply was thinking only (end_turn, no text, no call), five times running.
For the Qwen4 family only:
  * the thinking has a ceiling by effort (qwen4_dialect.THINK_BUDGET), closed with Qwen4's wrap-up (`</think>`, the answer right after);
  * a stop id inside the thinking is dropped and the position sampled again with the stop ids banned for a few tokens; after
    STRAY_STOP_RETRIES the thinking is closed the same way;
  * the Qwen form (Flash-Next) is unchanged: a stop id in its thinking still ends the reply.

    python -m unittest serve.test_qwen4_thinkfix -v
"""
import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import qwen4_dialect as D  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import IM_END, ByteTokenizer, Service, serve  # noqa: E402


class ThinkTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")


class PassEngine:
    """Each generate() call plays the next script (ids, cut at max_new); records each pass's max_new and logit_bias."""

    def __init__(self, tok, scripts, logit_bias=1):
        self.tok, self.max_context = tok, 1 << 16
        self.scripts = [tok.encode(s, parse_special=True) for s in scripts]
        self.passes = []
        self.info = {"logit_bias": logit_bias}
        self.batch = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        script = self.scripts[min(len(self.passes), len(self.scripts) - 1)]
        self.passes.append({"max_new": max_new, "bias": dict((sampling or {}).get("logit_bias") or {}), "prompt": list(ids)})
        for t in script[:max_new]:
            if cancel.is_set():
                return
            yield t


class Base(unittest.TestCase):
    template = ROOT / "tests/data/qwen4/chat_template.jinja"
    family = "qwen4"

    def setUp(self):
        self.tok = ThinkTokenizer()
        self.engine = PassEngine(self.tok, ["x"])
        self.svc = Service(self.engine, self.tok, ChatTemplate(self.template))
        self.svc.set_family(self.family)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.set_family(None)

    def play(self, *scripts, logit_bias=1):
        self.engine.__init__(self.tok, list(scripts), logit_bias)

    def messages(self, effort="xhigh", max_tokens=128000, **extra):
        body = {"model": "m", "max_tokens": max_tokens, "messages": [{"role": "user", "content": "Build it."}],
                "thinking": {"type": "enabled", "budget_tokens": max_tokens - 1}, "output_config": {"effort": effort}, **extra}
        req = urllib.request.Request(self.base + "/v1/messages", data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())

    @staticmethod
    def parts(r):
        return ("".join(b.get("thinking", "") for b in r["content"] if b["type"] == "thinking"),
                "".join(b.get("text", "") for b in r["content"] if b["type"] == "text"))


class Qwen4(Base):
    def test_budget_table(self):
        self.assertEqual(D.think_budget({"output_config": {"effort": "max"}}), D.THINK_BUDGET["max"])
        self.assertEqual(D.think_budget({"reasoning_effort": "LOW"}), D.THINK_BUDGET["low"])
        self.assertEqual(D.think_budget({"reasoning": {"effort": "xhigh"}}), D.THINK_BUDGET["xhigh"])
        self.assertEqual(D.think_budget({}), D.DEFAULT_THINK_BUDGET)
        self.assertTrue(D.THINK_BUDGET["low"] < D.THINK_BUDGET["high"] < D.THINK_BUDGET["xhigh"] <= D.THINK_BUDGET["max"])

    def test_stray_stop_in_thinking_is_sampled_again(self):
        self.play("I will load EffectComp<|endoftext|>", "oser and go.", " Done.</think>Here it is." + IM_END)
        r = self.messages()
        thinking, text = self.parts(r)
        self.assertEqual(thinking, "I will load EffectComposer and go. Done.")
        self.assertEqual(text, "Here it is.")
        self.assertEqual(r["stop_reason"], "end_turn")
        p = self.engine.passes
        self.assertEqual(len(p), 3)
        self.assertEqual(p[1]["max_new"], D.STRAY_STOP_BAN)                    # the short pass ...
        self.assertEqual({p[1]["bias"].get(t) for t in self.svc.stop_ids}, {-100.0})   # ... with the stop ids banned
        self.assertEqual(p[2]["bias"], {})                                      # then on without the ban
        self.assertEqual(p[1]["prompt"], p[0]["prompt"] + self.tok.encode("I will load EffectComp"))   # the stop id dropped

    def test_no_bias_engine_samples_again_unbanned(self):
        self.play("Think<|endoftext|>", "ing.</think>Ok." + IM_END, logit_bias=0)
        thinking, text = self.parts(self.messages())
        self.assertEqual((thinking, text), ("Thinking.", "Ok."))
        self.assertEqual(self.engine.passes[1]["bias"], {})

    def test_retries_then_the_thinking_is_closed(self):
        n = D.STRAY_STOP_RETRIES
        self.play(*(["a<|endoftext|>"] * (n + 1)), "Answer." + IM_END)
        r = self.messages()
        thinking, text = self.parts(r)
        self.assertEqual(thinking, "a" * (n + 1) + D.WRAP_UP[:-len("</think>")])
        self.assertEqual(text, "Answer.")
        self.assertEqual(r["stop_reason"], "end_turn")

    def test_effort_budget_closes_the_thinking(self):
        long = ("abcdefghij" * 1000)[:D.THINK_BUDGET["low"] + 500]
        self.play(long + "</think>never" + IM_END, "Visible answer." + IM_END)
        r = self.messages(effort="low")
        thinking, text = self.parts(r)
        self.assertEqual(len(thinking), D.THINK_BUDGET["low"] + len(D.WRAP_UP) - len("</think>"))
        self.assertTrue(thinking.endswith("time to give my answer.\n"))
        self.assertEqual(text, "Visible answer.")
        self.assertEqual(self.engine.passes[1]["prompt"][-1], self.tok.encode("</think>", parse_special=True)[0])

    def test_a_request_budget_of_its_own_wins(self):
        long = ("abcdefghij" * 1000)[:D.THINK_BUDGET["low"] + 500]
        self.play(long + "</think>Kept." + IM_END)
        thinking, text = self.parts(self.messages(effort="low", reasoning_budget_tokens=0))
        self.assertEqual((len(thinking), text), (len(long), "Kept."))

    def test_the_real_cap_is_max_tokens(self):
        self.play(("klmnopqrst" * 600)[:5000])
        r = self.messages(effort="low", max_tokens=2000)       # the budget is cut to leave the answer room (#984)
        thinking, text = self.parts(r)
        self.assertEqual(r["stop_reason"], "max_tokens")
        self.assertLess(len(thinking), 2000)


class FlashNextUnchanged(Base):
    template = ROOT / "serve/chat_template.jinja"
    family = None

    def test_stop_in_thinking_still_ends(self):
        self.play("I will load EffectComp<|endoftext|>", "never")
        r = self.messages()
        thinking, text = self.parts(r)
        self.assertEqual((thinking, text, r["stop_reason"]), ("I will load EffectComp", "", "end_turn"))
        self.assertEqual(len(self.engine.passes), 1)


if __name__ == "__main__":
    unittest.main()
