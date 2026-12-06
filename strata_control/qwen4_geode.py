"""strata_control/qwen4_geode.py - Qwen4-35B-A3B with Geode's q4i GPTQ pack (strata-nvfp4 0.2.15-nvfp4.8).

What the fork needs to run it, in one place, for tools/bundle_model.py (prepare-model.cmd / start-server.cmd) and setup.py:

* the files: ready-made on Hugging Face (REPO at REVISION, FILES pins size and SHA-256 of each), nothing is converted;
* the DFlash2 drafter: RadixArk's (DRAFTER), whose repository states no licence, so it is fetched from its origin and
  packed on the PC (tools/dflash2_pack.py; the result is checked against the pack measured here);
* the engine: the q4_lite build (ENGINE, beside the Flash-Next engine and its cuBLAS);
* plan(): the engine flags for this PC from the card's memory and compute capability and the installed RAM, or
  Unsupported with the reason.  Measured on an RTX 5090 + 128 GB, the smaller cards by --vram-reserve-mib, less RAM by a
  locked-pages ballast, the older generations by PTX + STRATA_EMULATE_CC, and on a real RTX 4060 Laptop 8 GB / 64 GB.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass, field

FAMILY = "qwen4-geode-q4i"
TITLE = "Qwen4-35B-A3B Geode q4i"
REPO = "Maximilian228/Geode-Qwen4-35B-A3B-q4i-Strata"
REVISION = "08036c995e44bdced40757994cc8ddf634ad033b"                       # the commit the files were uploaded at (pinned at publish; empty: not published yet)
MODEL_DIR = "models/qwen4-geode-q4i"
ENGINE = "engine/strata-q4lite.exe"
MODEL_NAME = "qwen4-35b-a3b-geode-q4i"
CONFIG = "config/strata-qwen4-geode-q4i.json"
CONFIG_UNCENSORED = "config/strata-qwen4-geode-q4i-uncensored.json"

# path in REPO (and under MODEL_DIR) -> (bytes, sha256); tools/bundle_model.py --write turns it into model-files-qwen4.json
FILES: dict[str, tuple[int, str]] = {
    "expert-profile-40x256.bin": (81944, "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c"),
    "mmproj-Qwen4-35B-A3B-BF16.gguf": (902822112, "fa3362663e3f003bf4b5af85b263beab3f9ca2deb1375b4237445cba3e159b2e"),
    "mtp/dense.bin": (67713024, "1585d34cfbaafbd4998f80c4d1ea3da65994a70ea97c35d5e9c0dd2e84b963c5"),
    "mtp/dense.txt": (1639, "25f1c58d5116948398598440d1e01f6cc779e34caddf68ef936be7f8170a386a"),
    "mtp/draft_vocab.bin": (235852, "25d7fd1670a2e0ec885868d1718d410a3baab03bceeacf0a156cf93ffe4e1ef4"),
    "mtp/experts.bin": (452988928, "a18417f181d3c72a9d07d9296c627a249f0559d63c384174a7111ea5b315b07e"),
    "mtp/experts.txt": (88, "7357e7712837c4f75e24e3aa5778c4dc99f36368a9cd81914bbafcc34f3000ca"),
    "pack/dense.bin": (809791680, "7d76330a81b9409efa8b0d5e668a4ca9c57f489259560c715882fb617c1a858a"),
    "pack/experts.bin": (18119557120, "0232efaced28f8517c21e2bf9fa1a8609517ea5cf0d911499770c522d260a199"),
    "pack/index.txt": (106543, "583b478c297bb952933259558b56d40f8b4cd48d788e95bd30ddf61fde8385fe"),
    "pack/native_experts.txt": (1325, "f28dce966a60c4798a87d6d4d79a839d81fa1d0b558439a3c6c397f48cd9e6af"),
    "pack/tokenizer/chat_template.jinja": (11373, "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"),
    "pack/tokenizer/merges.txt": (3600844, "080cf95432173729d160346b7882bd2a644b07f7a3813a3eb73f4e66787bfde9"),
    "pack/tokenizer/token_type.json": (744960, "4b6efcb1612066847b5ad7522d44908d311484f022bd521f470daa621c29db36"),
    "pack/tokenizer/tokenizer.json": (536, "3fb7a67360ce4d41c7092eb6411f8f4925bed65ea99cbe57ed19f2ffe4ae7ea5"),
    "pack/tokenizer/vocab.json": (5737005, "4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4"),
    "ple-fp8.gguf": (20480459136, "4865f3a4cc591a2bbc9522250221aca48eb0cb0cbb0c9e1314617295f317b68b"),
    "qwen4-geode-q4i-dense.gguf": (2437451680, "37183012aeab77c0f71673c17e5cc8a0f0f09688d258589db7664b9f81c73657"),
    "refusal/refusal.gguf": (164896, "ab8919ca0708d7fbbe3baa24ea790ddbf0f2cd5860c8c5b991bc9c215882b39a"),
    "refusal/refusal.json": (12285, "8fc35a11083e02d1a664e0851058dd6da418789fcf747f74b9396654137e108d"),
    "token-embd-bf16.gguf": (1017119040, "95543f691711bd0408ac021eff8a813ff52d416fbe1fe9a2543656fa52357877"),
}

# RadixArk's DFlash2 drafter for Qwen4-35B-A3B: no licence in its repository, so it is not redistributed - fetched at this
# revision and packed here into the Q8_0 pack the engine reads (byte for byte the pack measured on the RTX 5090)
DRAFTER = {
    "repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
    "revision": "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7",
    "files": {"model.safetensors": (790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
              "config.json": (2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f")},
    "pack": "dflash2/qwen4-dflash2.q8_0.pack",
    "pack_bytes": 539374592,
    "pack_sha256": "f168caf3e37613a2ac9c2e35fef6ff39ced9df0edd8aa6cdc226fc93a8e7420b",
}

TRAINED_CONTEXT = 1048576           # Qwen4-35B-A3B was trained for 1,048,576 tokens (Qwen's card, the GGUF)
MAX_CONTEXT = 524288                # the largest this fork offers (measured to 512K; 1M needs more VRAM than the experts can spare)
MIN_CC = 75                         # RTX 20 (Turing): the engine's oldest code
REFUSAL = {"file": "refusal/refusal.gguf", "scale": 0.625, "layers": (13, 32)}   # Geode's refusal mask (layers 13-32)


class Unsupported(Exception):
    """This PC cannot run the model; the message says why and what would."""


@dataclass
class Hardware:
    vram_mib: int                   # the card's total memory as the driver reports it (an 8 GB card: ~8188)
    ram_gib: float                  # installed RAM as Windows reports it
    cc: int                         # compute capability x 10 (RTX 4060: 89)
    name: str = ""


@dataclass
class Plan:
    context: int
    drafter: str                    # "dflash2" (Auto: DFlash2 drafts, the MTP layer beside it) | "mtp"
    spec: int
    prefill: int
    vram_reserve_mib: int
    notes: list[str] = field(default_factory=list)
    image_max_tokens: int = 4096    # a picture's tokens: the encoder borrows expert slots for it (~1.1 GiB at 4096), so
    image_min_tokens: int = 3072    # smaller cards read pictures smaller and stay on the GPU path


def _installed_ram_gib() -> float:
    if os.environ.get("STRATA_EMULATE_RAM_GIB"):
        return float(os.environ["STRATA_EMULATE_RAM_GIB"])
    if os.name == "nt":
        kb = ctypes.c_ulonglong(0)
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
            return kb.value / (1 << 20)
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1 << 30)
    except (ValueError, OSError, AttributeError):
        return 0.0


def detect(gpu: int = 0) -> Hardware:
    """The card (nvidia-smi, the driver's own tool) and the installed RAM. STRATA_EMULATE_CC / STRATA_EMULATE_RAM_GIB (the
    engine's test knobs) and STRATA_ASSUME_VRAM_MIB (setup's, for a test on a bigger card) override what is read."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits",
                          "-i", str(gpu)], capture_output=True, text=True, timeout=30,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if out.returncode != 0 or not out.stdout.strip():
        raise Unsupported("no NVIDIA graphics card answered (nvidia-smi). This model needs a GeForce RTX 20, 30, 40 or 50 "
                          "card and an NVIDIA driver 580 or newer")
    name, mem, cc = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    major, _, minor = cc.partition(".")
    hw = Hardware(vram_mib=int(float(mem)), ram_gib=_installed_ram_gib(), cc=int(major) * 10 + int(minor or 0), name=name)
    if os.environ.get("STRATA_EMULATE_CC"):
        hw.cc = int(os.environ["STRATA_EMULATE_CC"])
    if os.environ.get("STRATA_ASSUME_VRAM_MIB"):
        hw.vram_mib = int(os.environ["STRATA_ASSUME_VRAM_MIB"])
    return hw


def plan(hw: Hardware) -> Plan:
    """The engine flags for this PC.  The context is the largest that starts with room for the experts' minimum cache,
    never cut for speed; the drafter is what measured faster on that class of card."""
    gib = hw.vram_mib / 1024
    if hw.cc < MIN_CC:
        raise Unsupported(f"{hw.name or 'this card'} (compute capability {hw.cc / 10:.1f}) is older than the engine supports: "
                          "an RTX 20 (Turing) or newer is needed")
    if gib < 5.5:
        raise Unsupported(f"{hw.name or 'the card'} has {gib:.1f} GB of VRAM; this model needs a card with 6 GB or more "
                          "(the dense weights, the K/V cache and the experts' minimum cache)")
    if hw.ram_gib and hw.ram_gib < 30:
        raise Unsupported(f"{hw.ram_gib:.0f} GB of RAM is installed; this model needs 32 GB or more (the experts the card "
                          "does not hold, 18 GB in all, wait in RAM)")
    if gib < 7 and hw.ram_gib and hw.ram_gib < 44:
        # measured (6 GB card emulated with 32 GB of RAM): 28-40 tok/s, 527 tok/s of prompt and under 10 GB of RAM left
        raise Unsupported(f"{hw.name or 'the card'} has {gib:.1f} GB of VRAM and the PC {hw.ram_gib:.0f} GB of RAM: with a "
                          "6 GB card this model needs 48 GB of RAM or more (with 32 GB the card's expert cache is almost "
                          "empty, it ran at ~30 tokens/s and left Windows under 10 GB); an 8 GB card works with 32 GB")
    notes: list[str] = []
    # The engine decides the RAM mode itself (0.2.15-nvfp4.8): every expert in RAM where they fit with 16 GiB beside them
    # (a 48 GB PC and up), else its low-RAM mode (the experts the card does not hold pinned in RAM, 10 GiB left free).
    # With 60 GB or more the K/V also streams from pinned RAM (32,768 positions a layer stay on the card), so every card
    # takes the full context; with less the whole K/V stays on the card and the context follows the card.  Pictures are
    # read on the GPU (in borrowed expert slots) except in the low-RAM mode, where the CPU reader reads them, smaller.
    if gib >= 30:                   # RTX 5090: every expert in VRAM, DFlash2 drafting measured fastest, big prompt chunks
        p = Plan(MAX_CONTEXT, "dflash2", 8, 16384, 700)
    elif gib >= 20:                 # RTX 3090 / 4090: not measured with DFlash2; the MTP as on the smaller cards
        p = Plan(MAX_CONTEXT, "mtp", 3, 16384, 700)
    else:                           # 6-16 GB cards (an RTX 4060 Laptop 8 GB measured MTP 2 drafts fastest)
        p = Plan(MAX_CONTEXT, "mtp", 2, 4096, 700)
    ram = hw.ram_gib or 128.0
    if ram < 60:                    # no KV streaming: the K/V of the whole context on the card
        if gib < 7:                 # 6 GB: measured, the K/V of 131,072 tokens (1.5 GiB) left no room for the experts' cache
            p.context = 65536
        elif gib < 10:              # 8 GB (measured on the RTX 4060 Laptop: 524,288 left no room for the cache)
            p.context = 262144
    if gib < 7:                     # 6 GB: the expert cache has no room for the GPU picture reader (1.1 GB): CPU reader
        p.image_max_tokens, p.image_min_tokens = 1024, 512
    if ram < 36:                    # the engine's low-RAM mode: pictures on the CPU reader
        p.image_max_tokens, p.image_min_tokens = 1024, 512
        notes.append("with less than 36 GB of RAM the engine keeps only the experts the card does not hold in RAM and pictures "
                     "are read on the CPU")
    notes.append("the n-gram table (20 GB) is read from the SSD as needed (keep the model on an NVMe drive); "
                 "\"--ple-io\", \"ram\" in the run config's args keeps it in RAM instead")
    if p.context > TRAINED_CONTEXT:
        notes.append(f"context {p.context:,} tokens: past the {TRAINED_CONTEXT:,} the model was trained on, as the GGUF allows")
    p.notes = notes
    return p


def engine_args(p: Plan, model_dir: str = MODEL_DIR, data_dir: str = "data") -> list[str]:
    """The run config's "args" for a plan (paths relative to the bundle folder)."""
    m = model_dir.rstrip("/")
    args = ["--pack", f"{m}/pack", "--native", f"{m}/qwen4-geode-q4i-dense.gguf",
            "--native-dense-gguf", f"{m}/qwen4-geode-q4i-dense.gguf", "--ple-gguf", f"{m}/ple-fp8.gguf",
            "--embd-gguf", f"{m}/token-embd-bf16.gguf", "--expert-profile", f"{m}/expert-profile-40x256.bin",
            "--expert-cache", "auto", "--kv", "int8", "--max-context", str(p.context), "--prefill", str(p.prefill),
            "--mtp", f"{m}/mtp", "--mtp-hnorm", "stream"]
    if p.drafter == "dflash2":
        args += ["--draft", "auto", "--draft-model", f"{m}/{DRAFTER['pack']}", "--spec", str(p.spec), "--draft-cap", "8",
                 "--draft-mtp-spec", "3", "--draft-conf", "0.25"]
    else:
        args += ["--spec", str(p.spec)]
    lo, hi = REFUSAL["layers"]
    args += ["--control-vector-scaled", f"{m}/{REFUSAL['file']}:{REFUSAL['scale']}", "--control-vector-layer-range",
             str(lo), str(hi), "--cvec-mode", "project", "--cvec-dir", "per-layer",
             "--vram-reserve-mib", str(p.vram_reserve_mib)]
    return args


def run_config(p: Plan, *, uncensored: bool, model_dir: str = MODEL_DIR) -> dict:
    """The run config serve/server.py starts (start-server.cmd): Geode's refusal mask is always loaded; "uncensored" is
    the default of the per-request switch (the chat page's Disable censorship, the API's "uncensored")."""
    return {
        "exe": ENGINE,
        "args": engine_args(p, model_dir),
        "drafting_args": "as_written",        # these drafter flags start as written (the drafting table is Flash-Next's)
        "uncensored": bool(uncensored),
        "cwd": ".",
        "tokenizer": f"{model_dir}/pack/tokenizer",
        "model_name": MODEL_NAME + ("-uncensored" if uncensored else ""),
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
        "anthropic_thinking": "on_request",
        "log": "strata.log",
        "host": "127.0.0.1",
        # pictures: the encoder (mmproj, BF16) runs inside the engine from pinned RAM and borrows expert slots while it
        # reads one; strata-vision.exe is the CPU reader it falls back to
        "vision": {"exe": "engine/strata-vision.exe", "mmproj": f"{model_dir}/mmproj-Qwen4-35B-A3B-BF16.gguf",
                   "model": f"{model_dir}/qwen4-geode-q4i-dense.gguf", "gpu": False, "max_tokens": p.image_max_tokens,
                   "min_tokens": p.image_min_tokens, "in_engine": True, "preload": True},
        "plan": {"context": p.context, "drafter": p.drafter, "spec": p.spec, "prefill": p.prefill,
                 "vram_reserve_mib": p.vram_reserve_mib, "image_max_tokens": p.image_max_tokens},
    }


def describe(hw: Hardware, p: Plan) -> str:
    drafter = "DFlash2 (Auto, the MTP layer beside it)" if p.drafter == "dflash2" else f"the MTP layer, {p.spec} drafts a step"
    return (f"{hw.name or 'GPU'}: {hw.vram_mib / 1024:.0f} GB VRAM, compute {hw.cc / 10:.1f}, {hw.ram_gib:.0f} GB RAM -> "
            f"context {p.context:,}, drafting with {drafter}, prompt chunks of {p.prefill:,}, pictures up to {p.image_max_tokens:,} "
            f"tokens, {p.vram_reserve_mib} MiB of VRAM kept free")
