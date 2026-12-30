"""tools/bundle_start.py - start-server.cmd's model choice (strata-nvfp4 0.2.15-nvfp4.8), then serve.server.

    start-server.cmd                       the model prepare-model.cmd prepared last (config\\model.txt); asked when
                                           several are prepared and none was chosen yet
    start-server.cmd qwen4                 Qwen4-35B-A3B Geode q4i (censored by default)
    start-server.cmd qwen4-uncensored      the same model, Geode's refusal mask on by default
    start-server.cmd flash-next            Qwen3.8-Flash-Next (NVFP4 GPTQ)
    start-server.cmd venus                 Agent-Venus-125BA6B (NVFP4 GPTQ)
    start-server.cmd nano                  Mistral 5 Nano 95B Preview (RTX 50)
    start-server.cmd nano-uncensored       the same model, this fork's refusal mask on by default
    start-server.cmd --pick                ask, even when one was chosen before

Every other argument goes to serve.server (e.g. --port 9000).  The choice is remembered in config\\model.txt.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NANO = "models/mistral-5-nano/Mistral-5-Nano-Preview-MXFP4.basalt.sha256"
CONFIGS = {   # key -> (run config, title, file that says the model is prepared)
    "qwen4": ("strata-qwen4-geode-q4i.json", "Qwen4-35B-A3B Geode q4i", "models/qwen4-geode-q4i/pack/experts.bin.sha256"),
    "qwen4-uncensored": ("strata-qwen4-geode-q4i-uncensored.json", "Qwen4-35B-A3B Geode q4i, uncensored",
                         "models/qwen4-geode-q4i/pack/experts.bin.sha256"),
    "flash-next": ("strata-qwen-nvfp4-gptq.json", "Qwen3.8-Flash-Next 125B (NVFP4 GPTQ)",
                   "models/qwen-nvfp4-gptq/pack/experts.bin.sha256"),
    "venus": ("strata-venus-nvfp4-gptq.json", "Agent-Venus-125BA6B (NVFP4 GPTQ)",
              "models/venus-nvfp4-gptq/pack/experts.bin.sha256"),
    "nano": ("strata-mistral-5-nano.json", "Mistral 5 Nano 95B Preview", NANO),
    "nano-uncensored": ("strata-mistral-5-nano-uncensored.json", "Mistral 5 Nano 95B Preview, uncensored", NANO),
}
ALIASES = {"flashnext": "flash-next", "fn": "flash-next", "qwen4-geode-q4i": "qwen4", "agent-venus": "venus",
           "qwen4-geode-q4i-uncensored": "qwen4-uncensored", "mistral-5-nano": "nano", "mistral-5-nano-uncensored": "nano-uncensored"}


def prepared() -> list[str]:
    return [k for k, (cfg, _t, mark) in CONFIGS.items() if (ROOT / "config" / cfg).is_file() and (ROOT / mark).is_file()]


def pick(argv: list[str]) -> tuple[str | None, list[str]]:
    rest, chosen, ask = [], None, False
    for a in argv:
        k = ALIASES.get(a.lower(), a.lower())
        if chosen is None and k in CONFIGS:
            chosen = k
        elif a == "--pick":
            ask = True
        else:
            rest.append(a)
    have = prepared()
    if chosen:
        if chosen not in have:
            sys.exit(f"{CONFIGS[chosen][1]} is not prepared yet: run prepare-model.cmd {chosen} first.")
        return chosen, rest
    last = ROOT / "config" / "model.txt"
    remembered = next((k for k in have if last.is_file() and last.read_text(encoding="utf-8").strip() == CONFIGS[k][0]), None)
    if remembered and not ask:
        return remembered, rest
    if len(have) == 1 and not ask:
        return have[0], rest
    if not have:
        return None, rest
    print("Which model?")
    for i, k in enumerate(have, 1):
        print(f"  {i}) {CONFIGS[k][1]}")
    default = have.index(remembered) + 1 if remembered else 1
    if not sys.stdin.isatty():
        return have[default - 1], rest
    while True:
        a = input(f"Number [{default}]: ").strip() or str(default)
        if a.isdigit() and 1 <= int(a) <= len(have):
            return have[int(a) - 1], rest


def main() -> int:
    key, rest = pick(sys.argv[1:])
    if key is None:
        print("The model is not prepared yet: run prepare-model.cmd first.")
        return 1
    cfg = CONFIGS[key][0]
    (ROOT / "config" / "model.txt").write_text(cfg + "\n", encoding="utf-8")
    try:
        plan = json.loads((ROOT / "config" / cfg).read_text(encoding="utf-8")).get("plan")
    except (OSError, ValueError):
        plan = None
    print(f"Starting {CONFIGS[key][1]} (config\\{cfg})" + (f": context {plan['context']:,}, drafter {plan['drafter']}" if plan else ""))
    os.chdir(ROOT)
    return subprocess.call([sys.executable, "-m", "serve.server", "--engine", "strata", "--config", "config\\" + cfg,
                            "--port", "8080", *rest])


if __name__ == "__main__":
    sys.exit(main())
