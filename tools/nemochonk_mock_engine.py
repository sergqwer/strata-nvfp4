"""A stand-in for strata-nano.exe --serve (Basalt's serve protocol, engines/basalt/src/program/serve/): no GPU, canned replies.  For serve's tests.

    nemochonk_mock_engine.py --serve --script replies.json [--record lines.txt] [--delay S] [--bwait N] [--room-after N] <the engine's own flags>

--script: a list of {"reply": [ids], "match": [ids]}: a request gets the first entry whose `match` is in its prompt (none: any).
--bwait N: the first N admissions beside a running slot are answered BWAIT.  --room-after N: a slot's reply ends `room` after N tokens.
What it prints is what the engine prints, no more: P before T, BP before BT, BADM 0/1/2, 17 DONE fields, 11 BDONE fields, ENC OK/ERR, and unasked INFO / PL / CONV lines."""
from __future__ import annotations

import json
import os
import shlex
import sys
import threading
import time

VOCAB, EOS, IMG = 262144, 2, 10
VALUED = {"--script", "--record", "--delay", "--bwait", "--room-after", "--max-context", "--max-running", "--model", "--adapter", "--vram-reserve-mib", "--kv", "--resident-budget-gib"}
SWITCHES = {"--serve", "--vision"}
out_lock = threading.Lock()


def say(*lines: str) -> None:
    with out_lock:
        sys.stdout.write("".join(x + "\n" for x in lines))
        sys.stdout.flush()


def flags(argv: list[str]) -> dict:
    o, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a in SWITCHES:
            o[a] = True
        elif a in VALUED and i + 1 < len(argv):
            o[a] = argv[i + 1]
            i += 1
        else:                                            # as the engine: an option it does not know ends the start
            sys.stderr.write(f"error: unknown option {a}\n")
            sys.exit(2)
        i += 1
    return o


def inside(needle: list[int], hay: list[int]) -> bool:
    n = len(needle)
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


class Mock:
    def __init__(self, o: dict):
        self.o = o
        self.ctx = int(o.get("--max-context", 32768))
        n = int(o.get("--max-running", 1))
        self.slots = n if n >= 2 else 0
        self.active: dict[int, threading.Event] = {}
        self.stop = threading.Event()
        self.delay = float(o.get("--delay", 0))
        self.bwait = int(o.get("--bwait", 0))
        self.script = json.load(open(o["--script"], encoding="utf-8"))

    def record(self, line: str) -> None:
        if "--record" in self.o:
            with open(self.o["--record"], "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def reply(self, ids: list[int]) -> list[int]:
        return next((e["reply"] for e in self.script if not e.get("match") or inside(e["match"], ids)), [EOS])

    def parse(self, line: str):
        """-> (geni, max_new, keys, embeddings path, ids), or an ERR text."""
        head, _, rest = line.partition(" ")
        geni = head.endswith("I")
        first, _, rest = rest.partition(" ")
        keys = {}
        while "=" in rest.split(" ", 1)[0]:
            kv, _, rest = rest.partition(" ")
            k, _, v = kv.partition("=")
            keys[k] = v
        path, _, idtext = rest.rpartition(" ") if geni else ("", "", rest)
        ids = [int(x) for x in idtext.split(",") if x]
        f = {k: float(keys[k]) for k in ("temperature", "top_p", "min_p", "penalty_repeat") if k in keys}
        if not 0.0 < f.get("top_p", 1.0) <= 1.0:
            return "sampling top_p: 0 < top_p <= 1"
        if int(keys.get("penalty_last_n", 0)) > 4096:
            return "sampling penalty_last_n: 0 to the engine's penalty window (4096)"
        if int(keys.get("logprobs", -1)) > 20:
            return "sampling logprobs: 0 to 20 alternatives"
        if int(first) + len(ids) + 8 > self.ctx:
            return f"context_overflow prompt={len(ids)} max_new={first} context={self.ctx}: request exceeds the context window"
        if keys.get("adapter") and f"name={keys['adapter']}" not in self.o.get("--adapter", "").split(","):
            return f"adapter: no adapter has the name '{keys['adapter']}'"
        if geni:
            if "--vision" not in self.o:
                return "this engine was started without --vision: images are not available"
            with open(path, encoding="ascii") as fh:
                rows = sum(int(x) for x in fh.read().split())
            if ids.count(IMG) != rows:
                return f"the prompt holds {ids.count(IMG)} image tokens, the embeddings {rows} rows"
        return geni, int(first), keys, path, ids

    @staticmethod
    def lp(keys: dict, t: int) -> str | None:
        k = int(keys.get("logprobs", -1))
        return None if k < 0 else " ".join([str(t), "-0.250000"] + [f"{i}:{-0.25 - n:.6f}" for n, i in enumerate((t, 1000, 1001)[:k])])

    def solo(self, line: str) -> None:
        got = self.parse(line)
        if isinstance(got, str):
            return say("ERR " + got)
        _geni, max_new, keys, _path, ids = got
        n, made, finish = len(ids), 0, "length"
        say(f"RESUME 0 {n} {max_new}", f"PL {n // 2} {n} 1.0", f"PP {n} {n} 5.0 1000.0")
        for t in self.reply(ids)[:max_new]:
            if self.stop.is_set():
                finish = "cancel"
                break
            p = self.lp(keys, t)
            say(*([f"P {p}"] if p else []), f"T {t}")
            made += 1
            if t == EOS:
                finish = "stop"
                break
            time.sleep(self.delay)
        say(f"DONE {made} {n} 5.0 9.0 {finish} 1 2 0 30 40 5 6 7.5 {n} 3 4 5.0", "CONV parked=0 bytes=0 retained=0 evictions=0 dropped=0 refused=0")

    def admit(self, line: str) -> None:
        head, slot, rest = line.split(" ", 2)
        b = int(slot)
        if not self.slots or not 0 <= b < self.slots or b in self.active:
            return say(f"ERR BGEN: no such free slot ({self.slots} slots) or a bad max_new")
        got = self.parse(("GENI " if head == "BGENI" else "GEN ") + rest)
        if isinstance(got, str):
            return say("ERR " + got)
        if self.active and self.bwait > 0:
            self.bwait -= 1
            return say(f"BWAIT {b}")
        _geni, max_new, keys, _path, ids = got
        n, toks = len(ids), self.reply(ids)[:max_new]
        say(f"RESUME 0 {n} {max_new}", f"PP {n} {n} 5.0 1000.0")
        first = b == 0                                   # slot 0 is the solo session: its admission makes the first token
        if first:
            p = self.lp(keys, toks[0])
            say(*([f"P {p}"] if p else []), f"T {toks[0]}")
        goes_on = not first or (toks[0] != EOS and max_new > 1)
        say(f"DONE {int(first)} {n} 5.0 0.0 {'length' if goes_on else 'stop'} 0 0 0 1 2 0 0 0.0 {n} 0 1 5.0")
        if goes_on:
            self.active[b] = threading.Event()
        say(f"BADM {b} {0 if not goes_on else 1 if first else 2}")
        if goes_on:
            threading.Thread(target=self.decode, args=(b, toks, int(first), keys, self.active[b]), daemon=True).start()

    def decode(self, b, toks, made, keys, stop) -> None:
        finish, room = "length", int(self.o.get("--room-after", 0))
        while made < len(toks):
            win = toks[made:made + (made % 3 + 1)]       # a verify window's kept drafts come in one BT line, as the engine prints them
            time.sleep(self.delay * len(win))
            if stop.is_set():
                finish = "cancel"
                break
            if EOS in win:
                win = win[:win.index(EOS) + 1]
            if room:
                win = win[:max(1, room - made)]
            say(*(f"BP {b} {p}" for p in (self.lp(keys, t) for t in win) if p), f"BT {b} " + " ".join(map(str, win)))
            made += len(win)
            if win[-1] == EOS:
                finish = "stop"
                break
            if room and made >= room:
                finish = "room"
                break
        self.active.pop(b, None)
        say(f"BDONE {b} {made} {finish} 9.0 1 2 3 30 40 4 0", f"INFO running={len(self.active)} preempted=0")

    def encode(self, line: str) -> None:
        lex = shlex.shlex(line[4:], posix=True)          # std::quoted: a backslash is an escape only inside quotes
        lex.whitespace_split, lex.commenters, lex.escape = True, "", "\\" if '"' in line else ""
        img, out = list(lex)
        if "--vision" not in self.o:
            return say("ENC ERR this engine was started without --vision")
        with open(img, "rb") as f:
            data = f.read()
        if not data.startswith(b"\x89PNG"):
            return say("ENC ERR cannot decode the image")
        w, h = (int.from_bytes(data[16 + 4 * i:20 + 4 * i], "big") for i in (0, 1))
        nx, ny = max(1, w // 28), max(1, h // 28)
        n = (nx + 1) * ny                                # each line and its break (the last one: the end mark)
        with open(out, "w", encoding="ascii") as f:
            f.write(f"{n} ")
        say(f"ENC OK {n} {nx} {ny} 1.5 fit={nx * 28}x{ny * 28}")

    def run(self) -> None:
        say(f"INFO logit_bias={VOCAB} context={self.ctx} spec=1 mtp_max=3 lookup=0"
            + (f" batch_slots={self.slots} slot_cache=1 slot0_solo=1 solo_any_slot=1 continuous=1 slot_bias=1" if self.slots else "")
            + " engine=0.12.0", f"INFO expert_slots=1234 vram_free_mib=900 kv=fp8 vision={int('--vision' in self.o)}", f"READY {self.ctx} stop")
        for line in sys.stdin:
            line = line.rstrip("\r\n")
            self.record(line)
            if line == "QUIT":
                break
            if line == "STOP":
                self.stop.set()
            elif line.startswith("BSTOP "):
                ev = self.active.get(int(line.split()[1]))
                if ev:
                    ev.set()
            elif line.startswith("BYIELD "):
                pass
            elif line.startswith(("BGEN ", "BGENI ")):
                self.admit(line)
            elif line.startswith(("GEN ", "GENI ")):
                self.stop = threading.Event()
                threading.Thread(target=self.solo, args=(line,), daemon=True).start()
            elif line.startswith("ENC "):
                self.encode(line)
            elif line == "VRAM" or line.startswith("VRAM "):
                mib = int(line.split()[1]) if " " in line else 700
                say("ERR mistral5: VRAM needs one slot and a segmented, unfrozen expert cache" if self.slots else
                    f"VRAM reserve_mib={mib} expert_slots=1000 vram_free_mib={mib + 50}")
            else:
                say("ERR expected: GEN <max_new> <id,id,...>, GENI <max_new> <file> <id,id,...> or GENT <max_new> <nbytes> + text")


if __name__ == "__main__":
    Mock(flags(sys.argv[1:])).run()
    os._exit(0)
