"""serve/nemochonk_kind.py: the run config's part, Basalt's lines as StrataEngine reads them, the request keys; and the parser's own rules (serve/nemochonk_parser.py)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import nemochonk_dialect as D, nemochonk_kind as K, server as S
from serve.nemochonk_parser import NemochonkOutputParser

TOOLS = [{"name": "ns.look", "parameters": {"type": "object", "properties": {}}}, {"name": "f", "parameters": {}}]


def lines(*x, **kw):
    return [ln.rstrip("\n") for ln in K.translate((i + "\n" for i in x), **kw)]


class Lines(unittest.TestCase):
    def test_logprobs_follow_their_token(self):
        self.assertEqual(lines("P 7 -0.5 7:-0.5 8:-1", "T 7", "T 9", "PP 1 2 3 4"), ["T 7", "LP -0.5 7:-0.5 8:-1", "T 9", "PP 1 2 3 4"])
        self.assertEqual(lines("P 7 -0.5 7:-0.5 8:-1", "T 7", drop_own=lambda: True), ["T 7", "LP -0.5 8:-1"])

    def test_slots(self):
        self.assertEqual(lines("BADM 1 2", "BADM 1 1", "BADM 1 0", "BP 1 7 -0.1", "BT 1 7", "WAIT 1 90", "BDONE 1 5 room 9.0 1 2", "BDONE 1 5 stop 9.0"),
                         ["BADM 1 1", "BADM 1 1", "BADM 1 0", "BT 1 7", "BDONE 1 5 length 9.0 1 2", "BDONE 1 5 stop 9.0"])
        self.assertTrue(lines("BWAIT 2")[0].startswith("ERR BGEN: "))
        self.assertEqual(lines("BT 0 7 8 9", "BDONE 0 4 stop 9.0"), ["BT 0 7", "BT 0 8", "BT 0 9", "BDONE 0 4 stop 9.0"])      # one line a window

    def test_info_and_errors(self):
        self.assertEqual(lines("INFO logit_bias=262144 context=8 engine=0.12.0"), ["INFO logit_bias=1 context=8 engine=0.12.0"])
        self.assertEqual(lines("INFO logit_bias=262144 batch_slots=3"), ["INFO logit_bias=0 batch_slots=3"])
        self.assertEqual(lines("INFO logit_bias=262144 batch_slots=3 slot_bias=1"), ["INFO logit_bias=1 batch_slots=3 slot_bias=1"])
        self.assertEqual(lines("ERR context_overflow prompt=9 max_new=8 context=7 slot=1: too long: 9"), ["ERR too long: 9"])
        self.assertEqual(lines("ERR sampling top_p: bad"), ["ERR sampling top_p: bad"])


class RequestLine(unittest.TestCase):
    def test_the_servers_request_line_reads_both_engines(self):
        nano = ("basalt serve: prompt 1086 tokens = 45 reused + 1041 read in 232 ms (4491.4 tok/s), net read in 230 ms (4529.8 tok/s), "
                "1960 generated in 4638 ms (422.6 tok/s), drafts accepted 1151 of 2112, 2 checkpoints")
        for line in (nano, nano.replace("net read in 230 ms (4529.8 tok/s), ", "")):
            m = S.ENGINE_REQUEST.search(line)
            self.assertEqual([m[k] for k in ("prompt", "reused", "read", "pp", "gen", "gen_ms", "tg")], ["1086", "45", "232", "4491.4", "1960", "4638", "422.6"])


class Config(unittest.TestCase):
    def test_which_configs(self):
        for cfg, want in (({"arch": "nemochonk", "exe": "basalt.exe"}, True), ({"exe": r"D:\x\strata-nano.exe"}, True), ({"exe": "/x/strata-nano"}, True),
                          ({"exe": r"D:\strata-nano\strata.exe"}, False), ({"arch": "qwen4exp", "exe": "strata.exe"}, False), ({}, False)):
            self.assertIs(K.is_nemochonk(cfg), want, cfg)

    def test_args_pass_through(self):
        args = ["--model", "m", "--max-context", "262144", "--kv", "int8"]
        self.assertEqual(S.engine_args({"arch": "nemochonk", "exe": "x", "args": args, "drafting": "auto"}), args)
        self.assertEqual(S.engine_args({"arch": "nemochonk", "exe": "x", "args": args, "parallel": 2, "vision": {"gpu": True}}), args + ["--max-running", "2", "--vision"])
        cfg = K.prepare_config({"exe": "strata-nano.exe", "args": args + ["--max-running", "4"], "vision": True})
        self.assertEqual((cfg["arch"], cfg["parallel"], K.reads_pictures(cfg), "vision" in cfg), ("nemochonk", 4, True, False))
        self.assertEqual(S.engine_args(cfg), cfg["args"])
        self.assertEqual((S.default_model_name(cfg), S.model_card_sampling("nemochonk", True)), ("mistral-5-nano", {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}))

    def test_a_path_with_spaces(self):
        self.assertEqual(K.quoted(r"C:\a\b.img"), r"C:\a\b.img")
        self.assertEqual(K.quoted(r"C:\a b\c.img"), r'"C:\\a b\\c.img"')


class Keys(unittest.TestCase):
    def keys(self, **sampling):
        eng = S.NanoEngine.__new__(S.NanoEngine)
        eng.info = {}
        return eng.sampling_keys(sampling)

    def test_only_the_engines_own(self):
        self.assertEqual(self.keys(temperature=1.0, min_p=0.005, strata_checkpoint=False, strata_prefix={"tokens": 5}, strata_img_keys=["ab"], experimental_speed_projection=True),
                         " temperature=1.0 min_p=0.005")
        self.assertEqual(self.keys(logprobs=True, top_logprobs=3), " logprobs=3")
        self.assertEqual(self.keys(logprobs=True, top_logprobs=3, allowed_token_ids=[5, 6]), " logprobs=20")

    def test_a_continued_reply_is_marked(self):
        self.assertEqual(S.NanoEngine.pen_from_key(None, 10, 14), " reply=10")
        self.assertEqual(S.NanoEngine.pen_from_key(None, 10, 10), "")


class Uncensored(unittest.TestCase):
    """The refusal vector: adapter=uncensored for the requests that ask for it, by themselves or by the config's default."""
    ARGS = ["--model", "m", "--adapter", "data/x y.gguf,mode=project,name=uncensored"]

    def sent(self, request, config=None, args=None):
        """The keys the engine gets for `request` when the run config says `config` (None: nothing)."""
        eng = S.NanoEngine("strata-nano", self.ARGS if args is None else args, lazy=True)
        cfg = {} if config is None else {"uncensored": config}
        return eng.sampling_keys({**S.sampling_defaults_from_config(cfg), **S.uncensored_alias(request)}), eng

    def test_the_default_and_the_request(self):
        for config, request, on in ((True, {}, True), (False, {}, False), (None, {}, False), (True, {"uncensored": False}, False), (False, {"uncensored": True}, True),
                                    (None, {"uncensored": True}, True)):
            keys, eng = self.sent(request, config)
            self.assertEqual(keys, " adapter=uncensored" if on else "", (config, request))
            self.assertEqual(eng.info["cvec"], "project")

    def test_no_vector_loaded(self):
        for args in (["--model", "m"], ["--adapter", "a.gguf,mode=project,name=other"], ["--adapter", "name=uncensored"]):
            keys, eng = self.sent({"uncensored": True}, True, args)
            self.assertEqual((keys, eng.info["cvec"]), ("", 0), args)           # as on Strata's engine without one: answered, nothing switched

    def test_the_settings_page_knows_it(self):
        from serve import runconfig
        self.assertTrue(runconfig.has_projection({"args": self.ARGS}))
        self.assertFalse(runconfig.has_projection({"args": ["--model", "m"]}))


class Parser(unittest.TestCase):
    def run_(self, text, size=3, reason="stop", **kw):
        p = NemochonkOutputParser(tools=TOOLS, stream_tools=True, **kw)
        ev = [e for i in range(0, len(text), size) for e in p.feed(text[i:i + size])] + p.finish(reason)
        return p, ev

    def test_an_alias_and_a_name_that_is_not_declared(self):
        p, ev = self.run_('[TOOL_CALLS]ns__look[ARGS]{"a": 1}')
        self.assertEqual([e.call.name for e in ev if e.kind == "tool_call"], ["ns.look"])
        p, ev = self.run_('[TOOL_CALLS]nope[ARGS]{"a": 1}')
        self.assertEqual("".join(e.text for e in ev), '[TOOL_CALLS]nope[ARGS]{"a": 1}')
        self.assertEqual((p.unread, p.unread_names), (1, ["nope"]))

    def test_no_arguments_and_the_array_form(self):
        for text in ("[TOOL_CALLS]f[ARGS]{}", "[TOOL_CALLS]f[ARGS]", '[TOOL_CALLS][{"name": "f", "arguments": {}}]'):
            _, ev = self.run_(text)
            self.assertEqual([e.kind for e in ev], ["tool_start", "tool_args", "tool_call"], text)

    def test_state_for_the_budget(self):
        p = NemochonkOutputParser(tools=TOOLS)
        self.assertEqual(p.state, "content")
        p.feed("[THINK]a")
        self.assertEqual((p.state, p.clean, p.buf), ("reasoning", True, ""))
        p.feed("[/TH")
        self.assertFalse(p.clean)
        p.feed('INK][TOOL_CALLS]f[ARGS]{"x"')
        self.assertEqual((p.state, p.clean), ("call", False))

    def test_a_cut_call_is_not_run(self):
        _, ev = self.run_('[TOOL_CALLS]f[ARGS]{"a": [1, 2', reason="length")
        self.assertNotIn("tool_call", [e.kind for e in ev])


class PictureOrder(unittest.TestCase):
    def test_one_closing_picture_goes_first(self):
        t, i = {"type": "text", "text": "a"}, {"type": "image", "source": "s"}
        order = lambda *c: [p["type"] for p in D.picture_first([{"role": "user", "content": list(c)}])[0]["content"]]
        self.assertEqual(order(t, t, i), ["image", "text", "text"])
        for c in ((i, t), (t, i, t), (t, i, i), (i,)):
            self.assertEqual(order(*c), [p["type"] for p in c])


if __name__ == "__main__":
    unittest.main()
