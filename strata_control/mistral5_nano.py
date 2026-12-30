"""strata_control/mistral5_nano.py - Mistral 5 Nano (NemoChonk-Nano-95B-A7B Preview) (strata-nvfp4 0.2.15-nvfp4.14).

What the fork needs to run it, in one place, for tools/bundle_model.py (prepare-model.cmd / start-server.cmd) and setup.py:

* the files, at pinned revisions with size and SHA-256: the model as one Basalt pack (PACK: the release's own MXFP4 experts,
  bit for bit; dense MXFP8; MTP drafter and image encoder inside) and Mistral's tekken.json, from which the server's
  tokenizer folder is made here (tools/nemochonk_tokenizer.py);
* the engine: ENGINE, built from engines/basalt (Basalt, MIT) - its kernels are sm_120: GeForce RTX 50 only;
* the refusal mask (MASK, data/uncensor): loaded always, off unless "uncensored" is true (the config's or a request's);
* plan(): the engine flags for this PC, or Unsupported with the reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from strata_control.qwen4_geode import Hardware, Unsupported, detect  # noqa: F401 - the same reading of the card and the RAM

FAMILY = "mistral-5-nano"
TITLE = "Mistral 5 Nano 95B Preview, MXFP4"
LICENSE = "Mistral 5 Ecosystem Open-Weight License (https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)"
MODEL_DIR = "models/mistral-5-nano"
ENGINE = "engine/strata-nano.exe"
MODEL_NAME = "mistral-5-nano"
CONFIG = "config/strata-mistral-5-nano.json"
CONFIG_UNCENSORED = "config/strata-mistral-5-nano-uncensored.json"
PACK = "Mistral-5-Nano-Preview-MXFP4.basalt"
TOKENIZER = "tokenizer"                      # under MODEL_DIR, made from tekken.json
MASK = "data/uncensor/mistral-5-nano-uncensored.gguf"

# (repository, revision, file) -> (bytes, sha256)
FILES: dict[tuple[str, str, str], tuple[int, str]] = {
    ("jesdga/Mistral-5-Nano-Basalt", "3a5683425369909fd2b9cb48fb8793567c6e156b", PACK):
        (59214119810, "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200"),
    ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "001e8a39c5a0559a4da5683056bcc5547f0a2a18", "tekken.json"):
        (33528416, "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"),
}

TRAINED_CONTEXT = 1048576
CONTEXT = 524288                             # with a 32 GB card: measured, no slower than 262,144
CONTEXT_SMALL = 262144
MIN_CC = 120                                 # RTX 50 (Blackwell): the engine has no other code


@dataclass
class Plan:
    context: int
    vram_reserve_mib: int
    ram_cache_mib: int                       # parked conversations in RAM
    ram_free_mib: int                        # ... while this much RAM stays free
    notes: list[str] = field(default_factory=list)


def plan(hw: Hardware) -> Plan:
    gib = hw.vram_mib / 1024
    if hw.cc < MIN_CC:
        raise Unsupported(f"{hw.name or 'this card'} (compute capability {hw.cc / 10:.1f}) is not a GeForce RTX 50: this model's "
                          "engine is written for that generation only (its 4-bit MXFP4 / NVFP4 arithmetic is in the hardware)")
    if gib < 15:
        raise Unsupported(f"{hw.name or 'the card'} has {gib:.1f} GB of VRAM; this model needs an RTX 50 card with 16 GB or more")
    if hw.ram_gib and hw.ram_gib < 60:
        raise Unsupported(f"{hw.ram_gib:.0f} GB of RAM is installed; this model needs 64 GB or more (the experts the card does not "
                          "hold wait in page-locked RAM)")
    ram = hw.ram_gib or 128.0
    # 16 GB of VRAM with 64 GB of RAM (emulated): 8.2 GiB of RAM stayed free with no conversation parked
    cache, free = (16384, 8192) if ram >= 120 else (8192, 8192) if ram >= 90 else (2048, 6144)
    p = Plan(CONTEXT if gib >= 30 else CONTEXT_SMALL, 700, cache, free)
    if gib < 30:
        p.notes.append("measured on an RTX 5090, a 16 GB card only as a limit on it: a smaller card keeps fewer experts in VRAM and is slower")
    p.notes.append("a preview model: in very long sessions it can repeat its own reasoning; the server closes a thinking loop when it sees one")
    return p


def engine_args(p: Plan, model_dir: str = MODEL_DIR, mask: str = MASK) -> list[str]:
    """The run config's "args" for a plan (the engine's own flags, paths relative to the bundle folder)."""
    m = model_dir.rstrip("/")
    return ["--model", f"{m}/{PACK}", "--max-context", str(p.context), "--kv", "int8", "--stop-eos", "--vision",
            "--vram-reserve-mib", str(p.vram_reserve_mib),
            "--conversation-cache-mib", str(p.ram_cache_mib), "--conversation-cache-slots", "64",
            "--conversation-cache-min-free-mib", str(p.ram_free_mib),
            "--adapter", f"{mask},mode=project,name=uncensored"]


def run_config(p: Plan, *, uncensored: bool, model_dir: str = MODEL_DIR, mask: str = MASK) -> dict:
    """The run config serve/server.py starts: the refusal mask is loaded either way, "uncensored" is the default of the
    per-request switch (the chat page's Disable censorship, the API's "uncensored")."""
    return {
        "exe": ENGINE,
        "arch": "nemochonk",
        "args": engine_args(p, model_dir, mask),
        "uncensored": bool(uncensored),
        "cwd": ".",
        "tokenizer": f"{model_dir}/{TOKENIZER}",
        "model_name": MODEL_NAME + ("-uncensored" if uncensored else ""),
        "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},      # Mistral's
        "anthropic_thinking": "on_request",
        "reasoning_loop_recovery": "close",
        "log": "strata.log",
        "host": "127.0.0.1",
        "plan": {"context": p.context, "drafter": "mtp", "vram_reserve_mib": p.vram_reserve_mib, "ram_cache_mib": p.ram_cache_mib},
    }


def make_tokenizer(model_dir: Path) -> Path:
    """MODEL_DIR/tokenizer from tekken.json (once); tools/nemochonk_tokenizer.py checks that the file is the Tekken v15 it knows."""
    out = Path(model_dir) / TOKENIZER
    if not (out / "vocab.json").is_file() or not (out / "chat_template.jinja").is_file():
        import sys
        tools = str(Path(__file__).resolve().parents[1] / "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import nemochonk_tokenizer
        nemochonk_tokenizer.convert_tekken(Path(model_dir) / "tekken.json", out)
    return out


def describe(hw: Hardware, p: Plan) -> str:
    return (f"{hw.name or 'GPU'}: {hw.vram_mib / 1024:.0f} GB VRAM, compute {hw.cc / 10:.1f}, {hw.ram_gib:.0f} GB RAM -> context "
            f"{p.context:,} (int8 K/V), drafting with the model's MTP block, {p.ram_cache_mib / 1024:.0f} GB of RAM for parked "
            f"conversations, {p.vram_reserve_mib} MiB of VRAM kept free")
