"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on strata-nano.exe: the run config's part and the engine's line protocol.

strata-nano is Basalt (engines/basalt; its protocol: docs/architecture/serving.md and src/program/serve/).  Its serve protocol is Strata's with
differences; BasaltLines turns them into the lines StrataEngine reads, so the request code stays one:
    P <id> <lp> [id:lp ...] before `T <id>`      -> `LP <lp> [id:lp ...]` after it
    INFO logit_bias=<vocabulary>                 -> logit_bias=1 (with slots only when they take one: slot_bias=1)
    BADM <slot> 2 (it goes on, no token yet)     -> BADM <slot> 1
    BT <slot> <id> <id> ... (a window's tokens)  -> one BT line a token
    BWAIT <slot> (no KV room, nothing was read)  -> ERR BGEN: ... (the request waits for a slot again)
    BDONE ... room | error                       -> length
    ERR context_... k=v ...: text                -> ERR text
    BP / WAIT / XSLOT / XMAP                     -> dropped
The "uncensored" switch is Basalt's adapter=uncensored on the request's line where Strata's is cvec=1; without it a request has the plain model.
serve/server.py makes the classes: NanoEngine(BasaltLines, StrataEngine), NanoVision(EnginePictures, EngineVision)."""
from __future__ import annotations

import hashlib
import os
import queue
import re
import threading
from types import SimpleNamespace

from serve import nemochonk_dialect

FAMILY = "nemochonk"
EXE_NAMES = ("strata-nano",)
PENALTY_WINDOW = 4096            # the engine's largest penalty_last_n
KEYS = ("temperature", "top_p", "min_p", "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n", "logit_bias")


# ---- the run config
def is_nemochonk(cfg: dict) -> bool:
    name = re.split(r"[\\/]", str(cfg.get("exe") or ""))[-1].lower().removesuffix(".exe")
    return cfg.get("arch") == FAMILY or name in EXE_NAMES


def _value(args: list, flag: str):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def prepare_config(cfg: dict) -> dict:
    """The config with this family's facts in one place: "arch", "parallel" from --max-running, and a "vision" entry of any form as --vision
    (the engine reads the pictures; the entry's own keys mean nothing to it)."""
    cfg = {**cfg, "arch": FAMILY, "args": engine_args(cfg)}
    cfg.pop("vision", None)
    cfg.pop("user_args", None)
    slots = _value(cfg["args"], "--max-running")
    if slots is not None and str(slots).isdigit():
        cfg["parallel"] = int(slots)
    return cfg


def engine_args(cfg: dict) -> list[str]:
    """The config's args as they are (Basalt's own flags), with "user_args" over them, "parallel" as --max-running and --vision.  Nothing of the
    Flash-Next engine's is added."""
    from strata_control import user_args
    args = [str(x) for x in cfg.get("args") or []]
    if cfg.get("user_args"):
        args = user_args.merge(args, cfg["user_args"])
    n = cfg.get("parallel")
    if isinstance(n, int) and not isinstance(n, bool) and n > 0 and "--max-running" not in args:
        args += ["--max-running", str(n)]
    if cfg.get("vision") and "--vision" not in args:
        args.append("--vision")
    return args


MASK = "uncensored"               # the adapter's name: --adapter FILE,mode=project,name=uncensored


def has_mask(args) -> bool:
    """The engine loads the refusal-direction vector (an --adapter named "uncensored")."""
    args = [str(x) for x in args or []]
    return any(a == "--adapter" and f"name={MASK}" in b.split(",")[1:] for a, b in zip(args, args[1:]))


def reads_pictures(cfg: dict) -> bool:
    return "--vision" in (cfg.get("args") or [])


# ---- the engine's lines
_CONTEXT = re.compile(r"ERR context_\w+(?: \w+=\S+)*: ")


def translate(stream, drop_own=lambda: False):
    """The engine's stdout lines -> the lines StrataEngine reads (the table above).  `drop_own`: leave the chosen token out of its alternatives
    (allowed_token_ids: serve/server.py LogprobEntries puts it back itself)."""
    lp = None
    for line in stream:
        if line.startswith("P "):
            f = line.split()
            alts = [x for x in f[3:] if not (drop_own() and x.partition(":")[0] == f[1])]
            lp = "LP " + " ".join(f[2:3] + alts) + "\n"
            continue
        if line.startswith("T "):
            yield line
            if lp is not None:
                yield lp
        elif line.startswith("BT "):
            f = line.split()
            for t in f[2:]:
                yield f"BT {f[1]} {t}\n"
        elif line.startswith(("BP ", "WAIT ", "XSLOT ", "XMAP ")):
            continue
        elif line.startswith("INFO "):
            yield _info(line)
        elif line.startswith("BADM ") and line.split()[2:3] == ["2"]:
            yield f"BADM {line.split()[1]} 1\n"
        elif line.startswith("BWAIT "):
            yield f"ERR BGEN: no room for the conversation beside the running ones (slot {line.split()[1]})\n"
        elif line.startswith("BDONE "):
            f = line.split()
            if f[3:4] in (["room"], ["error"]):
                f[3] = "length"
            yield " ".join(f) + "\n"
        elif line.startswith("ERR context_"):
            yield _CONTEXT.sub("ERR ", line, count=1)
        else:
            yield line
        lp = None


def _info(line: str) -> str:
    f = line.split()
    slots = any(x.startswith("batch_slots=") and x != "batch_slots=0" for x in f)
    biased = not slots or "slot_bias=1" in f
    return " ".join(("logit_bias=" + str(int(biased and x != "logit_bias=0"))) if x.startswith("logit_bias=") else x for x in f) + "\n"


def quoted(path: str) -> str:
    """A path of an ENC line, whose fields the engine splits at spaces (std::quoted)."""
    if any(c in path for c in "\r\n\0"):
        raise ValueError("a picture's path cannot contain a line break")
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"' if any(c.isspace() or c == '"' for c in path) else path


class BasaltLines:
    """What StrataEngine does otherwise when the engine is strata-nano.  The class in serve/server.py sets `died` (EngineDied)."""
    died: type = RuntimeError
    YIELDS_MAX = 0                       # no BYIELD: a long prompt read is not interrupted for a short one
    BGEN_REFUSALS_MAX = 300              # a BWAIT is asked again every SLOT_PARK_S until a running request gives its room back
    PROJECTION_DEFAULT = False           # a loaded refusal vector acts only on a request (or a config) that says so
    _drop_own = False
    _no = "is not supported by the Mistral 5 Nano engine (strata-nano)"

    def __init__(self, exe, args, *a, **kw):
        super().__init__(exe, args, *a, **kw)
        self.info["cvec"] = "project" if has_mask(self.spawn[1]) else 0        # as Strata's own INFO cvec=

    @property
    def SOLO_LEG(self) -> bool:
        """A lone request may run outside the slots (GEN).  Not on an engine whose slots share one KV pool or whose slot 0 is that session."""
        info = self.info or {}
        return not (info.get("continuous") or info.get("slot0_solo"))

    def _is_eos(self, t: int) -> bool:
        return t in nemochonk_dialect.EOS_IDS

    # the stream
    def _engine_lines(self, proc):
        return translate(proc.stdout, lambda: self._drop_own)

    def _ready_pump(self, proc, out: queue.Queue) -> None:
        super()._ready_pump(SimpleNamespace(stdout=translate(proc.stdout)), out)

    def close(self):
        """With a conversation cache on disk the engine writes it out at QUIT (GBs): it gets the time Strata's own disk cache gets."""
        if (_value(self.spawn[1], "--conversation-cache-disk-mib") or "0") != "0":
            self.quit_s = max(300, getattr(self, "quit_s", 0))
        super().close()

    # the request line
    def sampling_keys(self, sampling: dict) -> str:
        """Strata's keys, those the engine has: values out of its range are brought into it, top_k is not cut at 64 (0: the whole vocabulary)."""
        base = [x.partition("=")[::2] for x in super().sampling_keys(sampling).split()]
        have = dict(base)
        out = {k: v for k, v in base if k in KEYS}
        if "top_p" in out and float(out["top_p"]) <= 0.0:
            out["top_p"] = "1e-06"
        if "penalty_last_n" in out:
            out["penalty_last_n"] = str(min(int(out["penalty_last_n"]), PENALTY_WINDOW))
        k = sampling.get("top_k")
        if isinstance(k, int) and not isinstance(k, bool) and k > 0:
            out["top_k"] = str(k)
        seed = sampling.get("seed")
        if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0:
            out["seed"] = str(seed)
        self._drop_own = "allowed" in have
        if "logprobs" in have and self.batch:      # (a slot's come on lines of their own, BP, which the slot reader does not take)
            raise ValueError("logprobs: not with several request slots on this engine; run it with one (no \"parallel\")")
        if "logprobs" in have:           # the engine has no allowed=: its 20 likeliest, filtered by the server
            out["logprobs"] = "20" if self._drop_own else have["logprobs"]
        if have.get("cvec") == "1" and self.info.get("cvec"):      # (no vector loaded: the switch does nothing, as on Strata's engine)
            out["adapter"] = MASK
        return "".join(f" {k}={v}" for k, v in out.items())

    def pen_from_key(self, orig_len: int, prompt_len: int) -> str:
        return f" reply={orig_len}" if prompt_len > orig_len else ""

    def _msg_at(self, prompt) -> int:
        return 0

    def _shorter_waiting(self, plen: int) -> bool:
        return False

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        return False

    def _coalesce(self, cancel, lead_prompt):
        return None

    # commands the engine does not have
    def pause(self, ttl_ms: int, release: bool = False, timeout: float | None = None) -> dict:
        raise ValueError(f"pausing {self._no}; POST /v1/vram or /unload frees its memory")

    def audit(self, timeout: float = 900.0) -> str:
        raise ValueError(f"the expert cache audit {self._no}")

    def regraph(self, timeout: float = 120.0) -> int:
        raise ValueError(f"freeing the window graphs {self._no}")

    def session_file(self, action: str, path: str) -> dict:
        raise ValueError(f"saving a conversation to a file {self._no}")

    # pictures
    def vision_encode(self, image: str, out: str, timeout: float | None = None) -> int:
        """`ENC <image> <out>` between requests -> the picture's rows (its line and end marks included)."""
        with self._exclusive_control():
            if not self.alive():
                raise self.died("the engine is not running")
            self._send(f"ENC {quoted(image)} {quoted(out)}")
            deadline = self.engine_clock() + (300.0 if timeout is None else timeout)
            while True:
                left = deadline - self.engine_clock()
                if left <= 0:
                    raise self.died("the engine did not answer the ENC command")
                try:
                    line = self.lines.get(timeout=max(0.1, left))
                except queue.Empty:
                    continue
                if line is None:
                    raise self.died("the engine ended")
                if line.startswith("ENC OK "):
                    return int(line.split()[2])
                if line.startswith(("ENC ERR", "ERR")):
                    raise ValueError(line.split("ERR", 1)[1].strip() or "the engine could not read the picture")


class EnginePictures:
    """The picture reader when only the engine has one: no reader process and no CPU fallback; a picture it cannot read is the request's error."""

    def __init__(self, log=None):
        self.dir = self.work_dir()
        self.lock = threading.Lock()
        self.cache: dict = {}
        self.proc, self.stopped, self.engine_of = None, True, None
        self.spawn, self.fallback = ([], log, None), None
        self.reader, self.on_cpu, self.cpu_note = "engine", False, None
        self.elastic, self.elastic_mib, self.elastic_idle_s, self.max_tokens = False, 0, 120.0, 0

    def restart(self):
        return None

    def encode(self, source, keep=()):
        data = self.normalize(source if isinstance(source, bytes) else self.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            self._ensure_dir()
            if key in self.cache:
                self.cache[key] = self.cache.pop(key)
                return self.cache[key]
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            try:
                n = self.engine_of().vision_encode(os.path.abspath(img), os.path.abspath(out))
            finally:
                img.unlink(missing_ok=True)
            self.cache[key] = (out, n)
            held = {str(p) for p in keep} | {str(out)}
            for old in list(self.cache):
                if len(self.cache) <= 64:
                    break
                if str(self.cache[old][0]) not in held:
                    self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]
