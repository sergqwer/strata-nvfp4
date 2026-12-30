"""tools/bundle_model.py - the Windows bundle's prepare-model.cmd: this fork's qwen-nvfp4-gptq (the original
Qwen3.8-Flash-Next, every expert NVFP4 by GPTQ) ready-made from Hugging Face at the revision setup.py pins, and the
image encoder setup installs beside it, each file checked against its SHA-256.  Nothing is converted.

    prepare-model.cmd                                  (runs: python tools\\bundle_model.py)
    python tools\\bundle_model.py --check               what is there and checked; downloads nothing
    python tools\\bundle_model.py --write FILE          the maintainer, in a clone: FILE from setup.py's tables

model-files.json (the bundle's root) lists every file: repository, revision, path in it, bytes, SHA-256 and where it
goes under models\\.  A file is done once "<name>.sha256" beside it holds the SHA-256 it was checked against; a
stopped download resumes (huggingface_hub keeps the partial file); a file that does not match is deleted, and the
next run fetches it again.  HF_ENDPOINT (a mirror) is honoured by huggingface_hub; the checks stay the same.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "model-files.json"
TABLE_VENUS = ROOT / "model-files-venus.json"          # strata-nvfp4 0.2.15-nvfp4.10: Agent-Venus-125BA6B NVFP4 GPTQ
TABLE_QWEN4 = ROOT / "model-files-qwen4.json"          # strata-nvfp4 0.2.15-nvfp4.8: Qwen4-35B-A3B Geode q4i
TABLE_NANO = ROOT / "model-files-nano.json"            # strata-nvfp4 0.2.15-nvfp4.14: Mistral 5 Nano
FAMILY = "qwen-nvfp4-gptq"
MODEL_DIR = "models/qwen-nvfp4-gptq"
CONFIG = "config/strata-qwen-nvfp4-gptq.json"
LINK_FROM = 64 << 20                                   # link_same: smaller files are simply downloaded
VENUS_FAMILY = "venus-nvfp4-gptq"
VENUS_DIR = "models/venus-nvfp4-gptq"
VENUS_CONFIG = "config/strata-venus-nvfp4-gptq.json"


def drafter(root: Path = ROOT, check_only: bool = False) -> int:
    """The DFlash2 drafter (incoai's, pinned and checked, packed here: strata_control/drafting_fetch.py) into models/qwen-nvfp4-gptq/dflash2,
    where Auto drafts with it: one CUDA card that holds as many experts as the RTX 5090 it was measured on (strata_control/drafting.py
    FORK_GPTQ_SETS).  Anywhere else the MTP drafts and nothing is fetched.  A failure is a message, not an error: the MTP drafts until a
    later run gets it.  -> 1 only for --check with the drafter missing."""
    sys.path.insert(0, str(root))
    from strata_control import drafting
    try:
        cfg = json.loads((root / CONFIG).read_text(encoding="utf-8"))
        backend, archs = drafting.detect_hardware()
        vram = drafting.card_vram_mib(cfg, backend, archs)
        wanted = drafting.choice_of("auto", model_name=cfg.get("model_name"), backend=backend, archs=archs,
                                    args=drafting.strip_mtp_flags(cfg.get("args") or []), vram_mib=vram) == "dflash2"
    except Exception as exc:  # noqa: BLE001 - no config or no card answer: the MTP drafts
        print(f"DFlash2 drafter: not looked for ({exc}); the MTP drafts")
        return 0
    data = root / MODEL_DIR
    if not wanted:
        print("DFlash2 drafter: not used on this card (the MTP drafts)")
        return 0
    if drafting.pack_ready(data):
        print("DFlash2 drafter: here")
        return 0
    if check_only:
        print(f"  missing: the DFlash2 drafter ({MODEL_DIR}/{drafting.FOLDER}, {drafting.DOWNLOAD_GB:g} GB to download)")
        return 1
    from strata_control import drafting_fetch
    print(f"DFlash2 drafter: {drafting.REPO} ({drafting.DOWNLOAD_GB:g} GB), packed for the engine here", flush=True)
    try:
        drafting_fetch.ensure(data, progress=lambda msg, done, total: None)
        if drafting.engine_reads_selector_q4(root / "engine" / "strata.exe"):
            drafting_fetch.convert_selector(data)          # the Q4_0 selector: 174 MiB less VRAM
    except Exception as exc:  # noqa: BLE001 - the MTP drafts until a later run gets it
        print(f"The DFlash2 drafter could not be prepared ({exc}). The model drafts with the MTP; run prepare-model.cmd again to retry.")
        return 0
    print(f"DFlash2 drafter: ready in {data / drafting.FOLDER}")
    return 0


def tuned_mtp(root: Path = ROOT, check_only: bool = False) -> int:
    """strata-nvfp4 0.2.15-nvfp4.4: Basalt's self-distilled draft layer into models/qwen-nvfp4-gptq/mtp/rt-tuned (pinned, checked:
    strata_control/drafting_fetch.py ensure_fork_tuned_mtp), which Auto's MTP drafts with on CUDA.  A failure is a message: the model's
    own layer drafts until a later run gets it.  -> 1 only for --check with the layer missing."""
    sys.path.insert(0, str(root))
    from strata_control import drafting
    mtp = root / MODEL_DIR / "mtp"
    if drafting.fork_tuned_mtp_complete(drafting.fork_tuned_dir_for(mtp)) and drafting.sync_fork_tuned_mtp(mtp):
        print("Tuned draft layer: here")
        return 0
    if check_only:
        print(f"  missing: the tuned draft layer ({MODEL_DIR}/mtp/{drafting.FORK_MTP_TUNED}, {drafting.FORK_MTP_TUNED_GB:g} GB to download)")
        return 1
    from strata_control import drafting_fetch
    print(f"Tuned draft layer: Basalt's self-distilled layer from {drafting.FORK_MTP_TUNED_REPO} ({drafting.FORK_MTP_TUNED_GB:g} GB)", flush=True)
    try:
        out = drafting_fetch.ensure_fork_tuned_mtp(mtp)
    except Exception as exc:  # noqa: BLE001 - the model's own layer drafts until a later run gets it
        print(f"The tuned draft layer could not be prepared ({exc}). The model drafts with its own layer; run prepare-model.cmd again to retry.")
        return 0
    print(f"Tuned draft layer: ready in {out}")
    return 0


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def mark_of(dst: Path) -> Path:
    return dst.with_name(dst.name + ".sha256")


def done(dst: Path, size: int, sha: str) -> bool:
    """Downloaded whole and checked against this SHA-256 (its mark), and still that size."""
    try:
        return dst.is_file() and dst.stat().st_size == size and mark_of(dst).read_text(encoding="utf-8").strip() == sha
    except OSError:
        return False


def load(table: Path = TABLE) -> dict:
    t = json.loads(table.read_text(encoding="utf-8"))
    for f in t["files"]:
        for k in ("repo", "revision", "path", "size", "sha256", "dir"):
            if k not in f:
                raise SystemExit(f"{table.name}: a file without {k!r}: {f}")
    return t


def fetch_one(f: dict, root: Path, download) -> Path:
    """Download one file (huggingface_hub, resumable) into root/<dir>/<path>, check it, mark it."""
    local = root / f["dir"]
    dst = local / f["path"]
    got = Path(download(repo_id=f["repo"], filename=f["path"], revision=f["revision"], local_dir=str(local)))
    if got.resolve() != dst.resolve():                  # huggingface_hub put it elsewhere: keep our layout
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(got), str(dst))
    size = dst.stat().st_size
    if size != f["size"]:
        dst.unlink(missing_ok=True)
        raise SystemExit(f"{f['path']}: {size} bytes, expected {f['size']} - deleted; run prepare-model.cmd again")
    print(f"  checking {f['path']} (SHA-256, {size / 1e9:.1f} GB) ...", flush=True)
    sha = sha256_file(dst)
    if sha != f["sha256"]:
        dst.unlink(missing_ok=True)
        raise SystemExit(f"{f['path']}: SHA-256 {sha}, expected {f['sha256']} - deleted (corrupt or not the pinned "
                         "file); run prepare-model.cmd again")
    mark_of(dst).write_text(sha + "\n", encoding="utf-8")
    return dst


def link_same(root: Path, rows: list) -> None:
    """A big file another prepared model already has here, checked (the n-gram table, 51 GB, is one file for Flash-Next and
    Agent-Venus): a hard link instead of a second download.  Where the drive has no hard links it is downloaded."""
    have = {}
    for t in (TABLE, TABLE_VENUS):
        if (root / t.name).is_file():
            for f in load(root / t.name)["files"]:
                p = root / f["dir"] / f["path"]
                if f["size"] >= LINK_FROM and done(p, f["size"], f["sha256"]):
                    have.setdefault(f["sha256"], p)
    for f in rows:
        dst, src = root / f["dir"] / f["path"], have.get(f["sha256"])
        if src is None or src == dst or done(dst, f["size"], f["sha256"]):
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            os.link(src, dst)
        except OSError:
            continue
        mark_of(dst).write_text(f["sha256"] + "\n", encoding="utf-8")
        print(f"  {f['path']}: the same file as {src.relative_to(root).as_posix()} (linked, not downloaded)")


def prepare(root: Path = ROOT, table: Path = TABLE, download=None, check_only: bool = False) -> int:
    """Download every file of one table (model-files.json: Flash-Next, model-files-venus.json: Agent-Venus,
    model-files-qwen4.json: Qwen4, model-files-nano.json: Mistral 5 Nano) into root."""
    t = load(table)
    if not check_only:
        link_same(root, t["files"])
    todo = [f for f in t["files"] if not done(root / f["dir"] / f["path"], f["size"], f["sha256"])]
    have = len(t["files"]) - len(todo)
    total = sum(f["size"] for f in t["files"])
    print(f"{t['title']}: {len(t['files'])} files, {total / 1e9:.1f} GB ({have} already here and checked)")
    if check_only or not todo:
        for f in todo:
            print(f"  missing or not checked: {f['dir']}/{f['path']}")
        return 0 if not todo else 1
    need = sum(f["size"] - ((root / f["dir"] / f["path"]).stat().st_size
                            if (root / f["dir"] / f["path"]).is_file() else 0) for f in todo)
    (root / "models").mkdir(exist_ok=True)
    free = shutil.disk_usage(root / "models").free
    if free < need + (1 << 30):
        raise SystemExit(f"not enough free space on this drive: ~{need / 1e9:.0f} GB more needed, {free / 1e9:.0f} GB free")
    if download is None:
        try:
            from huggingface_hub import hf_hub_download as download
        except ImportError:
            raise SystemExit("huggingface_hub is missing: run prepare-model.cmd (it installs requirements-model.txt)")
    for i, f in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {f['repo']}: {f['path']} ({f['size'] / 1e9:.1f} GB)", flush=True)
        fetch_one(f, root, download)
    print(f"All {len(t['files'])} files are here and checked.")
    return 0


def write_table(out: Path, family: str = FAMILY, model_dir: str = MODEL_DIR) -> None:
    """The maintainer: model-files.json (model-files-venus.json) from setup.py's NVFP4_REPOS (the family's pinned files) and the image encoder
    setup installs (its pinned repository; size and SHA-256 from the Hub's LFS record at that revision)."""
    import urllib.request
    sys.path.insert(0, str(ROOT))
    import setup                                        # a clone: setup.py is beside tools/
    files, why = setup.nvfp4_files(family)
    if why:
        raise SystemExit(f"{family}: {why}")
    rows = [{"repo": repo, "revision": rev, "path": path, "size": size, "sha256": sha, "dir": model_dir}
            for _comp, repo, rev, path, size, sha in files]
    base = setup.FAMILIES["qwen"]["mmproj_hf"]          # https://huggingface.co/<repo>/resolve/<revision>/
    parts = base.rstrip("/").split("/")
    repo, rev = "/".join(parts[3:5]), parts[6]
    api = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
    with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "strata-bundle"}), timeout=60) as r:
        info = json.loads(r.read().decode("utf-8"))
    s = next(x for x in info["siblings"] if x["rfilename"] == setup.MMPROJ)
    rows.append({"repo": repo, "revision": info["sha"], "path": setup.MMPROJ, "size": int(s["lfs"]["size"]),
                 "sha256": s["lfs"]["sha256"], "dir": "models"})
    table = {"family": family, "title": setup.NVFP4_FAMILIES[family]["title"],
             "note": f"tools/bundle_model.py {'--write' if family == FAMILY else '--write-venus'} from setup.py's NVFP4_REPOS: do not edit by hand", "files": rows}
    out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(rows)} files, {sum(x['size'] for x in rows) / 1e9:.1f} GB")


def write_table_qwen4(out: Path) -> None:
    """The maintainer: model-files-qwen4.json from strata_control/qwen4_geode.py (REPO at REVISION, FILES)."""
    sys.path.insert(0, str(ROOT))
    from strata_control import qwen4_geode as Q
    if not Q.REVISION:
        raise SystemExit("strata_control/qwen4_geode.py: REVISION is empty - upload the files first and pin the commit")
    rows = [{"repo": Q.REPO, "revision": Q.REVISION, "path": path, "size": size, "sha256": sha, "dir": Q.MODEL_DIR}
            for path, (size, sha) in Q.FILES.items()]
    table = {"family": Q.FAMILY, "title": Q.TITLE,
             "note": "tools/bundle_model.py --write-qwen4 from strata_control/qwen4_geode.py: do not edit by hand", "files": rows}
    out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(rows)} files, {sum(x['size'] for x in rows) / 1e9:.1f} GB")


def write_table_nano(out: Path) -> None:
    """The maintainer: model-files-nano.json from strata_control/mistral5_nano.py (FILES)."""
    sys.path.insert(0, str(ROOT))
    from strata_control import mistral5_nano as N
    rows = [{"repo": repo, "revision": rev, "path": path, "size": size, "sha256": sha, "dir": N.MODEL_DIR}
            for (repo, rev, path), (size, sha) in N.FILES.items()]
    table = {"family": N.FAMILY, "title": N.TITLE,
             "note": "tools/bundle_model.py --write-nano from strata_control/mistral5_nano.py: do not edit by hand", "files": rows}
    out.write_bytes((json.dumps(table, indent=1) + "\n").encode("utf-8"))
    print(f"wrote {out}: {len(rows)} files, {sum(x['size'] for x in rows) / 1e9:.1f} GB")


# ---------------------------------------------------------------- strata-nvfp4 0.2.15-nvfp4.8: which model
MODELS = {   # the menu: key -> (title, what it needs)
    "flash-next": ("Qwen3.8-Flash-Next 125B, NVFP4 GPTQ (text + pictures)",
                   "130 GB download; RTX 20-50 with 12 GB of VRAM or more, 64 GB of RAM or more"),
    "venus": ("Agent-Venus-125BA6B, NVFP4 GPTQ: inclusionAI's agentic fine-tune of Qwen3.8-Flash-Next (text + pictures)",
              "130 GB download (78 GB beside Flash-Next); the same PC as Flash-Next"),
    "qwen4": ("Qwen4-35B-A3B, Geode q4i",
              "44 GB download; RTX 20-50 with 6 GB of VRAM or more, 32 GB of RAM or more"),
    "qwen4-uncensored": ("Qwen4-35B-A3B, Geode q4i, uncensored (Geode's refusal mask on by default)",
                         "the same files as Qwen4-35B-A3B Geode q4i"),
    "nano": ("Mistral 5 Nano 95B Preview, MXFP4 (text + pictures)",
             "59 GB download; an RTX 50 card with 16 GB of VRAM or more, 64 GB of RAM or more"),
    "nano-uncensored": ("Mistral 5 Nano 95B Preview, uncensored (this fork's refusal mask on by default)",
                        "the same files as Mistral 5 Nano"),
}
ALIASES = {"flashnext": "flash-next", "qwen-nvfp4-gptq": "flash-next", "fn": "flash-next", "qwen4-geode-q4i": "qwen4",
           "agent-venus": "venus", "venus-nvfp4-gptq": "venus",
           "qwen4-geode-q4i-uncensored": "qwen4-uncensored", "mistral-5-nano": "nano", "mistral5": "nano",
           "mistral-5-nano-uncensored": "nano-uncensored"}


def choose(given: str | None, default: str) -> str:
    if given:
        key = ALIASES.get(given.lower(), given.lower())
        if key not in MODELS:
            raise SystemExit(f"unknown model {given!r}: one of {', '.join(MODELS)}")
        return key
    keys = list(MODELS)
    print("Which model?")
    for i, k in enumerate(keys, 1):
        title, needs = MODELS[k]
        print(f"  {i}) {title}{'   <- recommended for this PC' if k == default else ''}")
        print(f"     {needs}")
    if not sys.stdin or not sys.stdin.isatty():
        print(f"(no console to ask: {default})")
        return default
    while True:
        a = input(f"Number [{keys.index(default) + 1}]: ").strip()
        if not a:
            return default
        if a.isdigit() and 1 <= int(a) <= len(keys):
            return keys[int(a) - 1]


def recommended() -> str:
    """Flash-Next where the PC meets its requirements (12 GB of VRAM, 64 GB of RAM), else Qwen4."""
    sys.path.insert(0, str(ROOT))
    from strata_control import qwen4_geode as Q
    try:
        hw = Q.detect()
    except Exception:  # noqa: BLE001 - nothing answered: the old default
        return "flash-next"
    return "flash-next" if hw.vram_mib >= 11 * 1024 and hw.ram_gib >= 60 and hw.cc >= 75 else "qwen4"


def qwen4_drafter(root: Path, check_only: bool = False) -> int:
    """RadixArk's DFlash2 drafter for Qwen4 (no licence stated in its repository, so not redistributed): fetched at the pinned
    revision, packed here (tools/dflash2_pack.py, Q8_0) and checked against the pack measured on the RTX 5090.  A failure is a
    message: start-server then drafts with the MTP layer (the run config is written for it).  -> 1 for --check when missing."""
    sys.path.insert(0, str(root))
    from strata_control import qwen4_geode as Q
    d = Q.DRAFTER
    out = root / Q.MODEL_DIR / d["pack"]
    if done(out, d["pack_bytes"], d["pack_sha256"]):
        print("DFlash2 drafter: here")
        return 0
    if check_only:
        print(f"  missing: the DFlash2 drafter ({Q.MODEL_DIR}/{d['pack']}, 0.8 GB to download from {d['repo']})")
        return 1
    src = out.parent / "src"
    try:
        from huggingface_hub import hf_hub_download
        print(f"DFlash2 drafter: {d['repo']} (0.8 GB; its repository states no licence, so it comes from there and is packed here)", flush=True)
        got = {}
        for name, (size, sha) in d["files"].items():
            f = Path(hf_hub_download(repo_id=d["repo"], filename=name, revision=d["revision"], local_dir=str(src)))
            if f.stat().st_size != size or sha256_file(f) != sha:
                f.unlink(missing_ok=True)
                raise RuntimeError(f"{name} is not the pinned file (deleted)")
            got[name] = f
        import importlib.util
        spec = importlib.util.spec_from_file_location("strata_dflash2_pack", root / "tools" / "dflash2_pack.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tmp = out.with_suffix(".tmp")
        mod.pack(str(got["model.safetensors"]), str(got["config.json"]), str(tmp), say=lambda *_: None)
        if tmp.stat().st_size != d["pack_bytes"] or sha256_file(tmp) != d["pack_sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError("the packed drafter does not match the measured one (deleted)")
        os.replace(tmp, out)
        mark_of(out).write_text(d["pack_sha256"] + "\n", encoding="utf-8")
        shutil.rmtree(src, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001 - the MTP drafts instead
        print(f"The DFlash2 drafter could not be prepared ({exc}). The model drafts with its MTP layer; run "
              "prepare-model.cmd again to retry.")
        return 0
    print(f"DFlash2 drafter: ready in {out}")
    return 0


def qwen4_configs(root: Path, have_drafter: bool) -> list[Path]:
    """config/strata-qwen4-geode-q4i[-uncensored].json for this PC (strata_control/qwen4_geode.py plan)."""
    sys.path.insert(0, str(root))
    from strata_control import qwen4_geode as Q
    hw = Q.detect()
    p = Q.plan(hw)
    if p.drafter == "dflash2" and not have_drafter:
        p.drafter, p.spec = "mtp", 3
        p.notes.append("the DFlash2 drafter is not here yet: the MTP layer drafts (prepare-model.cmd again fetches it)")
    print(Q.describe(hw, p))
    for n in p.notes:
        print("  note: " + n)
    out = []
    for unc, rel in ((False, Q.CONFIG), (True, Q.CONFIG_UNCENSORED)):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(Q.run_config(p, uncensored=unc), indent=1) + "\n", encoding="utf-8")
        out.append(path)
    return out


def prepare_qwen4(root: Path, uncensored: bool, check_only: bool = False, download=None) -> int:
    sys.path.insert(0, str(root))
    from strata_control import qwen4_geode as Q
    try:
        hw = Q.detect()
        p = Q.plan(hw)
    except Q.Unsupported as exc:
        print(f"Qwen4-35B-A3B Geode q4i cannot run on this PC: {exc}.")
        return 2
    if not (root / Q.ENGINE).is_file():
        raise SystemExit(f"{Q.ENGINE} is missing: this bundle is older than 0.2.15-nvfp4.8 - run update.cmd first")
    rc = prepare(root, root / TABLE_QWEN4.name, download=download, check_only=check_only)
    if rc and not check_only:
        return rc
    have = True
    if p.drafter == "dflash2":
        rc = max(rc, qwen4_drafter(root, check_only))
        have = done(root / Q.MODEL_DIR / Q.DRAFTER["pack"], Q.DRAFTER["pack_bytes"], Q.DRAFTER["pack_sha256"])
    if check_only:
        return rc
    cfgs = qwen4_configs(root, have)
    (root / "config" / "model.txt").write_text(cfgs[1 if uncensored else 0].name + "\n", encoding="utf-8")
    print(f"Run config: {cfgs[1 if uncensored else 0].relative_to(root)} (start-server.cmd starts it; "
          f"start-server.cmd {'qwen4' if uncensored else 'qwen4-uncensored'} starts the other one)")
    return 0


def prepare_nano(root: Path, uncensored: bool, check_only: bool = False, download=None) -> int:
    """Mistral 5 Nano: the pack and tekken.json, the tokenizer folder made from it, both run configs for this PC."""
    sys.path.insert(0, str(root))
    from strata_control import mistral5_nano as N
    try:
        hw = N.detect()
        p = N.plan(hw)
    except N.Unsupported as exc:
        print(f"{N.TITLE} cannot run on this PC: {exc}.")
        return 2
    if not (root / N.ENGINE).is_file():
        raise SystemExit(f"{N.ENGINE} is missing: this bundle is older than 0.2.15-nvfp4.14 - run update.cmd first")
    print(f"License: {N.LICENSE}")
    rc = prepare(root, root / TABLE_NANO.name, download=download, check_only=check_only)
    if rc or check_only:
        return rc
    print(f"Tokenizer: {N.make_tokenizer(root / N.MODEL_DIR).relative_to(root)} (made from tekken.json)")
    print(N.describe(hw, p))
    for n in p.notes:
        print("  note: " + n)
    (root / "config").mkdir(exist_ok=True)
    for unc, rel in ((False, N.CONFIG), (True, N.CONFIG_UNCENSORED)):
        (root / rel).write_text(json.dumps(N.run_config(p, uncensored=unc), indent=1) + "\n", encoding="utf-8")
    cfg = N.CONFIG_UNCENSORED if uncensored else N.CONFIG
    (root / "config" / "model.txt").write_text(Path(cfg).name + "\n", encoding="utf-8")
    print(f"Run config: {cfg} (start-server.cmd starts it; start-server.cmd {'nano' if uncensored else 'nano-uncensored'} starts the other one)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="say what is there and checked; download nothing")
    ap.add_argument("--write", type=Path, metavar="FILE", help="the maintainer: write the table from setup.py")
    ap.add_argument("--write-venus", type=Path, metavar="FILE", help="the maintainer: model-files-venus.json")
    ap.add_argument("--write-qwen4", type=Path, metavar="FILE", help="the maintainer: model-files-qwen4.json")
    ap.add_argument("--write-nano", type=Path, metavar="FILE", help="the maintainer: model-files-nano.json")
    ap.add_argument("--plan", action="store_true", help="Qwen4 (or nano): print the flags this PC gets; download nothing")
    ap.add_argument("model", nargs="?", help="flash-next | venus | qwen4 | qwen4-uncensored | nano | nano-uncensored (asked when not given)")
    a = ap.parse_args(argv)
    if a.write:
        write_table(a.write)
        return 0
    if a.write_venus:
        write_table(a.write_venus, VENUS_FAMILY, VENUS_DIR)
        return 0
    if a.write_qwen4:
        write_table_qwen4(a.write_qwen4)
        return 0
    if a.write_nano:
        write_table_nano(a.write_nano)
        return 0
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if a.plan:
        sys.path.insert(0, str(ROOT))
        from strata_control import mistral5_nano, qwen4_geode
        Q = mistral5_nano if (a.model or "").startswith(("nano", "mistral")) else qwen4_geode
        try:
            hw = Q.detect()
            print(Q.describe(hw, Q.plan(hw)))
        except Q.Unsupported as exc:
            print(f"{Q.TITLE} cannot run on this PC: {exc}.")
            return 2
        return 0
    key = choose(a.model, recommended()) if not a.check or a.model else "flash-next"
    if key.startswith("qwen4"):
        return prepare_qwen4(ROOT, key == "qwen4-uncensored", check_only=a.check)
    if key.startswith("nano"):
        return prepare_nano(ROOT, key == "nano-uncensored", check_only=a.check)
    venus = key == "venus"
    rc = prepare(table=TABLE_VENUS if venus else TABLE, check_only=a.check)
    if rc == 0 and not a.check:
        (ROOT / "config").mkdir(exist_ok=True)
        (ROOT / "config" / "model.txt").write_text(Path(VENUS_CONFIG if venus else CONFIG).name + "\n", encoding="utf-8")
    if venus:                                       # it drafts with its own MTP layer: the drafters are Qwen's weights'
        return rc
    if rc == 0 or a.check:                          # the model's files first: the drafter is for a model that is here
        rc = max(rc, drafter(check_only=a.check))
        rc = max(rc, tuned_mtp(check_only=a.check))
    return rc


if __name__ == "__main__":
    sys.exit(main())
