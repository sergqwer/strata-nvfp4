"""tools/vendor_basalt.py CHECKOUT - copy the part of Basalt that runs Mistral 5 Nano into engines/basalt.

Basalt (https://github.com/jesdga95/basalt, MIT) is itself a fork of Strata.  Its `mistral5` model is the third engine of
this fork: engine/strata-nano.exe, spoken to with the same line protocol as strata.exe.  The copy holds the engine sources
of one model (MODELS) and nothing of the other ten, the Python server, the tests or the web pages.  VENDOR.json names the
commit and every file's SHA-256 as it was copied, so `--check` lists what this fork changed since.

    python tools/vendor_basalt.py D:/checkouts/basalt      replace engines/basalt by that checkout's files
    python tools/vendor_basalt.py --check                  the files that differ from the vendored commit
"""
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "engines" / "basalt"
MODELS = ("mistral5",)
TREES = ("src", "include", "cmake")
FILES = ("CMakeLists.txt", "LICENSE", "THIRD_PARTY_LICENSES", ".github/workflows/release.yml",   # its CUDA_VERSION is the build minimum
         "data/flags.toml", "data/min-driver.txt",
         "data/profiles/mistral5-72x512.prof", "data/draft-vocab/mistral5-mtp.txt")
EXTRA = ("src/models/qwen4exp/plan/device_main.cpp", "src/models/qwen4exp/plan/plan_main.cpp",      # helper programs CMake declares in every build
         "include/basalt/models/qwen4exp/plan/plan.hpp")
DIRS = ("data/bench/mistral5", "tools/flags", "tools/vision")


# what engine/strata-nano.exe reads at start beside its folder: also kept in the repository's own data/ (a clone and the bundle)
RUNTIME = ("data/profiles/mistral5-72x512.prof", "data/draft-vocab/mistral5-mtp.txt")


def sha(p: pathlib.Path) -> str:
    """The SHA-256 of the file with LF line ends: the same for a checkout with core.autocrlf on or off."""
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(root, *args) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


def wanted(name: str, all_models: set[str]) -> bool:
    if name in FILES or name in EXTRA or any(name.startswith(d + "/") for d in DIRS):
        return True
    parts = name.split("/")
    if parts[0] not in TREES or name.endswith((".md", ".png")):
        return False
    # src/models/<model>/..., include/basalt/models/<model>/...: only the models built here
    for i, p in enumerate(parts[:-1]):
        if p == "models" and parts[i + 1] in all_models and parts[i + 1] not in MODELS:
            return False
    return True


def check() -> int:
    v = json.loads((OUT / "VENDOR.json").read_text())
    now = {p.relative_to(OUT).as_posix(): p for p in OUT.rglob("*") if p.is_file() and p.name != "VENDOR.json"}
    now = {n: p for n, p in now.items() if not n.startswith(("bin/", "build"))}
    changed = [n for n, h in v["files"].items() if n in now and sha(now[n]) != h]
    print("Basalt", v["version"], v["commit"][:12])
    for label, names in (("changed", changed), ("added", sorted(set(now) - set(v["files"]))),
                         ("removed", sorted(set(v["files"]) - set(now)))):
        for n in names:
            print(f"  {label:8} {n}")
    for n in RUNTIME:
        if not (OUT.parents[1] / n).exists() or sha(OUT.parents[1] / n) != sha(OUT / n):
            print(f"  stale    {n} (the repository's copy)")
    return 0


def main() -> int:
    if sys.argv[1:] == ["--check"]:
        return check()
    src = pathlib.Path(sys.argv[1]).resolve()
    if git(src, "status", "--porcelain", "--", *TREES):
        sys.exit(f"{src}: the checkout has local changes")
    names = git(src, "ls-files").splitlines()
    all_models = {n.split("/")[2] for n in names if n.startswith("src/models/") and n.count("/") > 2}
    take = [n for n in names if wanted(n, all_models)]
    if OUT.exists():
        shutil.rmtree(OUT)
    files = {}
    for n in take:
        dst = OUT / n
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / n, dst)
        files[n] = sha(dst)
    for n in RUNTIME:
        (OUT.parents[1] / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OUT / n, OUT.parents[1] / n)
    text = (src / "CMakeLists.txt").read_text(encoding="utf-8")
    version = text.split("project(basalt VERSION ")[1].split()[0]
    (OUT / "VENDOR.json").write_bytes((json.dumps({
        "source": "https://github.com/jesdga95/basalt", "license": "MIT", "version": version,
        "commit": git(src, "rev-parse", "HEAD"), "models": list(MODELS), "files": files}, indent=1) + "\n").encode())
    print(f"{len(files)} files, {sum((OUT / n).stat().st_size for n in files) / 1e6:.1f} MB from {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
