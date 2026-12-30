# Strata NVFP4 — ready-made engine for Windows

Three models, text and pictures, each on one GeForce RTX 20, 30, 40 or 50 card:

- **Qwen3.8-Flash-Next** (125B hybrid MoE), the original model with every expert NVFP4 by this fork's GPTQ: 12 GB of
  VRAM or more and 64 GB of RAM or more (the sections below until *Qwen4-35B-A3B Geode q4i*);
- **Agent-Venus-125BA6B**, inclusionAI's agentic fine-tune of Flash-Next, the same way: the same PC, size and speed (see
  [Agent-Venus-125BA6B](#agent-venus-125ba6b));
- **Qwen4-35B-A3B Geode q4i** (35B MoE, 3B active) with Geode's q4i GPTQ pack: 8 GB of VRAM and 32 GB of RAM, or 6 GB and 48 GB (see [Qwen4-35B-A3B Geode q4i](#qwen4-35b-a3b-geode-q4i)).

`prepare-model.cmd` asks which (or `prepare-model.cmd flash-next | venus | qwen4 | qwen4-uncensored`); `start-server.cmd`
starts the one prepared last (`start-server.cmd qwen4`, `flash-next`, ... picks one; `--pick` asks). All are censored as
their makers ship them; for Qwen's two a switch turns that off (see Censorship).
Source, measurements and how it works: https://github.com/sergqwer/strata-nvfp4

## What you need

- **GPU:** GeForce RTX 20, 30, 40 or 50 with 12 GB of VRAM or more. Built and measured on an RTX 5090 (32 GB); the
  other generations' code paths were tested on it too. With less VRAM, lower `--max-context` in
  `config\strata-qwen-nvfp4-gptq.json` (the engine says so when it does not fit):

  | card's VRAM | `--max-context` | expert slots | decode, measured* |
  | --- | ---: | ---: | ---: |
  | 32 GB (RTX 5090) | 262144 | 7,352 | 111 tok/s |
  | 24 GB (RTX 3090 / 4090) | 131072 | 5,158 | 95 tok/s |
  | 16 GB (RTX 4080 / 5080 / 4060 Ti 16 GB) | 65536 | 2,422 | 67 tok/s |
  | 12 GB (RTX 3060 12 GB / 4070) | 32768 | 1,055 | 59 tok/s |

  \* On the RTX 5090 with the smaller card's VRAM budget (`--vram-reserve-mib`); a real card's own compute and PCIe
  make it slower. 12 GB at 262144 and 8 GB cards at any context stop with *no VRAM is left for the expert cache*.

- **Driver:** NVIDIA 580 or newer (CUDA 13). The CUDA runtime is inside `strata.exe` and cuBLAS is in `engine\`,
  so no CUDA toolkit is needed.
- **RAM:** 64 GB or more. With 92 GiB installed or more (a 96 GB PC) all 63 GiB of experts stay in RAM (~67 GiB in
  all); with less, the
  engine keeps only the ones the graphics card does not hold, hottest first, and reads the rest from the file when
  needed - by itself, 6 GB stay free for Windows. `--no-low-ram` in the config turns that off, `--low-ram` forces it,
  `--ram-budget GIB` caps it. With 64 GB and an RTX 5090 all of them fit (44 GiB): a 32K prompt waits 9.3 s
  (96+ GB: 5.7 s), the answer after it runs at 97 tokens/s, and the start takes ~16 s (measured on the RTX 5090 + 128
  GB PC with 60 GiB of RAM locked away, as on a 64 GB PC whose Windows uses 6 GB).

- **Pagefile: a fixed 64000 MB** (Win+R `sysdm.cpl` > Advanced > Performance Settings > Advanced > Virtual memory >
  Change: Custom size, initial and maximum 64000 MB, then restart). Windows allows all programs together to reserve
  only RAM + pagefile, and the engine reserves ~100 GiB (~80 in the low-RAM mode; Windows counts the GPU's memory
  too); nothing of the model is actually written to the pagefile. Short of it the expert cache is made smaller (the
  model can run significantly slower) or the start fails; the engine prints a `WARNING` below 60000 MB.
- **CPU:** any x86-64 with AVX2; AVX-512 (Zen 4/5) is used automatically for the CPU share of the experts.
- **Disk:** ~130 GB for the model files (129.7 GB with the image encoder). The start reads 63 GiB, so the fastest
  NVMe drive you have is the right place for this folder (the experts are in after ~7 s from a PCIe 5 drive; a
  PCIe 4 drive reads about half as fast).
- **Python 3.11 or newer** on PATH (the scripts make their own virtual environments here).

## Two steps

1. **`prepare-model.cmd`** — downloads the model ready-made:
   [Maximilian228/Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata](https://huggingface.co/Maximilian228/Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata)
   at the revision `model-files.json` pins (the same files setup.py installs: the expert pack, the dense GGUF, the
   FP8 n-gram table, the BF16 embedding, the MTP draft head) and the image encoder, 129.7 GB into `models\`. Every
   file is checked against its SHA-256; nothing is converted. If it stops, run it again and it resumes;
   `prepare-model.cmd --check` only says what is there. It also fetches Basalt's self-distilled draft layer
   (0.12 GB, `models\qwen-nvfp4-gptq\mtp\rt-tuned`, Qwen Community License 1.0), which the MTP drafts with on
   NVIDIA cards; after `update.cmd` from an older release, run `prepare-model.cmd` once to get it.
2. **`start-server.cmd`** — loads the model and serves it on **http://127.0.0.1:8080**:
   - a chat page at `http://127.0.0.1:8080/`
   - OpenAI API at `/v1/chat/completions`, Anthropic API at `/v1/messages` (Claude Code can point at it)
   - pictures too: attach them in the chat page, send `image_url` parts or Anthropic image blocks. The image encoder
     runs on the CPU (2-6 s a picture), so the graphics card keeps all its memory for the model
   - **the new interface at http://127.0.0.1:8791** (upstream Strata 0.2.0's app page, in your browser): once the model
     is ready the server starts it beside itself, prints `New interface: http://127.0.0.1:8791` and opens it. It uses
     this server's model - it starts no engine of its own - and stops when the server stops. The old page stays at
     `http://127.0.0.1:8080/`. Chats are kept by the browser for that address. Without `node\node.exe` the old page
     is the interface and one line says why; `set STRATA_APP_UI=0` leaves the new one out.

First start after a reboot is slower while Windows reads the files; later starts take ~8-15 s.

**`start-ui.cmd`** — only the new interface, for a model something else runs (a tray, a server on another port):
`start-ui.cmd http://127.0.0.1:8092/v1`, with the server's API key in `STRATA_ATTACH_KEY` (or a file named by
`STRATA_ATTACH_KEY_FILE`; never on the command line). Without an address it uses this folder's server and its config.
It sends the key only while the server answers and nothing while the page sits idle, so a tray still unloads its model
when idle; only a chat you send wakes it. What the new interface leaves out here: downloading, loading, tuning and
serving models (that is `prepare-model.cmd` and `start-server.cmd`), updating (`update.cmd`), sharing on the network
and the coding agent (not part of this release). It listens on 127.0.0.1 only.

## Agent-Venus-125BA6B

`prepare-model.cmd venus` downloads [Maximilian228/Agent-Venus-125BA6B-NVFP4-GPTQ-Strata](https://huggingface.co/Maximilian228/Agent-Venus-125BA6B-NVFP4-GPTQ-Strata)
(129.7 GB into `models\venus-nvfp4-gptq`, each file checked against its SHA-256; 78 GB when Flash-Next is here, because
the n-gram table is the same file and is linked). `start-server.cmd venus` starts it with
`config\strata-venus-nvfp4-gptq.json`; lower `--max-context` there on a smaller card, as in the table above. It drafts with
its own MTP layer.

It sometimes repeats itself without end in long thinking. `"reasoning_loop_recovery": "close"` in its config makes the
server notice that, end the thinking and let the model answer; `false` turns it off. Its accuracy against the BF16 original
is not measured. License: Qwen Community License 1.0.

## Qwen4-35B-A3B Geode q4i

`prepare-model.cmd qwen4` downloads [Maximilian228/Geode-Qwen4-35B-A3B-q4i-Strata](https://huggingface.co/Maximilian228/Geode-Qwen4-35B-A3B-q4i-Strata)
(44.3 GB into `models\qwen4-geode-q4i`, each file checked against its SHA-256) and writes
`config\strata-qwen4-geode-q4i.json` and `...-uncensored.json` for this PC's card and RAM - nothing to set by hand
(`python tools\bundle_model.py --plan` shows what it chose). It runs on `engine\strata-q4lite.exe`, the fork's Qwen4
engine. On a card with 30 GB of VRAM or more it also fetches RadixArk's DFlash2 drafter (0.8 GB) from its own
repository and packs it here; everywhere else the model's MTP layer drafts.

| PC (card, RAM) | context | drafting | decode tok/s (en / code / uk) | prompt tok/s (43K) | pictures |
| --- | ---: | --- | --- | ---: | --- |
| RTX 5090 32 GB, 128 GB | 524,288 | DFlash2 + MTP | 564 / 879 / 424 | 17,594 | GPU, 4,096 tokens |
| 16 GB sm_89 (RTX 40), 64 GB * | 524,288 | MTP 2 | 352 / 387 / 397 | 10,988 | GPU, 4,096 tokens |
| 12 GB sm_86 (RTX 30), 64 GB * | 524,288 | MTP 2 | 348 / 376 / 383 | 10,443 | GPU, 4,096 tokens |
| 8 GB sm_89 (RTX 40), 64 GB * | 524,288 | MTP 2 | 220 / 288 / 265 | 4,841 | GPU, 4,096 tokens |
| 6 GB sm_75 (RTX 20), 64 GB * | 524,288 | MTP 2 | 151 / 172 / 186 | 7,438 | CPU, 1,024 tokens |
| 12 GB sm_86 (RTX 30), 32 GB * | 524,288 | MTP 2 | 139 / 154 / 180 | 1,809 | CPU, 1,024 tokens |
| 8 GB sm_86 (RTX 30), 32 GB * | 262,144 | MTP 2 | 123 / 144 / 147 | 7,575 | CPU, 1,024 tokens |
| RTX 4060 Laptop 8 GB, 64 GB (real) | 524,288 | MTP 2 | 113-118 | ~1,800-2,000 | GPU |
| 6 GB card, 32 GB | - | - | setup refuses: ~30 tok/s and under 10 GB of RAM left | - | - |

Greedy, 256 tokens a chat, the release build, the n-gram table read from the SSD. \* emulated on the RTX 5090: the
card's generation by a PTX build (`STRATA_EMULATE_CC`), its memory by a VRAM reserve, the PC's RAM by locked pages, so
the memory classes are real but the bandwidth is the 5090's: real cards of that class decode slower. Free RAM stayed at
14 GB or more in every supported class.

- **Uncensored:** `prepare-model.cmd qwen4-uncensored` (or `start-server.cmd qwen4-uncensored`) starts it with Geode's
  refusal mask on by default; it is loaded either way and the chat page's *Disable censorship* switch or the API's
  `"uncensored"` changes it per request. Removing refusals removes a safety behaviour: what it writes is your responsibility.
- **Pictures** are read on the GPU in borrowed expert-cache slots (under a second); with less than 36 GB of RAM the
  CPU reader reads them, smaller (up to 1,024 picture tokens) and slower.
- **Context:** 524,288 tokens with 60 GB of RAM or more (the K/V streams from RAM) or a 12 GB card; with less RAM 262,144
  on an 8 GB card (65,536 on a 6 GB card with 48-60 GB).
- **The n-gram table** (20 GB) is read from the SSD as needed: keep `models\` on an NVMe drive. `"--ple-io", "ram"` added
  to the run config's `args` keeps it in RAM (about 19 GB more RAM used, 1-3% faster on an RTX 5090).
- **Not enough:** below 8 GB of VRAM with 32 GB of RAM, below 6 GB of VRAM, below 32 GB of RAM or older than an RTX 20,
  `prepare-model.cmd qwen4` says why and stops.

## Mistral 5 Nano 95B Preview

`prepare-model.cmd nano` downloads [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) (59.2 GB, one
file) and Mistral's `tekken.json` into `models\mistral-5-nano`, each checked against its SHA-256, makes the tokenizer folder and
writes `config\strata-mistral-5-nano.json` and `...-uncensored.json` for this PC. It runs on `engine\strata-nano.exe`, built from
[Basalt](https://github.com/jesdga95/basalt)'s Mistral engine (MIT).

- **PC:** a GeForce RTX 50 card with 16 GB of VRAM or more, 64 GB of RAM or more. On anything else `prepare-model.cmd nano` says why
  and stops before the download.
- **Speed:** RTX 5090 with 128 GB, 524,288 tokens of context: 355 tok/s in a conversation, 1,845 on structured output, 367 on prose;
  prompts at 16,073 (16K) and 20,873 (64K) tok/s. With the card limited to 16 GB and the PC to 64 GB, 262,144 tokens of context:
  180 / 682 / 223 and 12,922 / 17,498.
- **Uncensored:** `prepare-model.cmd nano-uncensored` (or `start-server.cmd nano-uncensored`) starts it with this fork's refusal mask
  on by default; the chat page's *Disable censorship* switch or the API's `"uncensored"` changes it per request. What it writes with
  the mask on is your responsibility.
- **Thinking** cannot be turned off, only set to `low`, `high` or `max`. A request that asks for none gets an empty thinking block.
- **Not on this engine:** pausing a reply, saving a conversation to a file, `POST /v1/audit` and `/v1/regraph`; log probabilities with
  several slots.
- License: Mistral 5 Ecosystem Open-Weight License (modified MIT; model-as-a-service businesses and companies above 1 billion US
  dollars of revenue need Mistral's licence).

## Updating

**`update.cmd`** downloads the newest release of this fork, checks it against the SHA-256 GitHub publishes for it,
and replaces the engine, the server and the tools. `config\`, `data\`, `models\` and the `.venv-*` folders stay;
the replaced program is kept in `.previous\`. Close the server (and `start-ui.cmd`) first. `update.cmd --check` only
says whether a newer release is out. When a release changes a file of `config\` or `data\`, one you did not change is replaced; one you
changed stays, and the release's goes beside it as `<name>.new`. The program is swapped by renames, each one noted
first: if a file in use stops it half way, the old program is put back - by the next `update.cmd` if it cannot be
right away.

The server asks GitHub at start, at most once a day, whether a newer release is out (nothing is downloaded); when one
is, its window and the chat page's header say so. `set STRATA_UPDATE_CHECK=0`, or `"update_check": false` in
`config\strata-qwen-nvfp4-gptq.json` (the chat page's About > Settings), turns that off.

## Measured (RTX 5090, Ryzen 9 9950X3D, 128 GB DDR5-5600, 262K context)

| | |
| --- | ---: |
| Writes a chat answer (English, Ukrainian, code, an agent turn; mean of 3 runs) | ~180 tokens/s |
| Reads a 32K prompt (an NVFP4 pack of the same format and size) | ~3.7 s |

## Settings

`config\strata-qwen-nvfp4-gptq.json` holds the engine flags: context (`--max-context`, up to 262144), KV cache
(`--kv int8`), paths. Environment switches:

- `STRATA_PREFILL_NVFP4=w4a8` (default) / `w4a4` (faster prompt reading, less accurate) / `fp16` (exact, slower)
- `--pcie-frac F` in the config: a fixed share of cache misses fetched over PCIe (by default the engine measures it)

## Censorship

The model declines what Qwen declines. The config loads this fork's refusal-direction projection
(`data\uncensor`, layers 8-33) and leaves it **off** (`"uncensored": false`): with it off, the answers are the
original model's. The chat page's **Disable censorship** switch (Sampling) and the API field `"uncensored": true`
turn it on for a request; `"uncensored": true` in the config makes on the default. Measured on this model: with
thinking on, 0 of 104 English and 0 of 30 Ukrainian held-out harmful requests refused, KL 0.026 to the original,
its thinking as long as the original's (`data\uncensor\README.md`). The vector is under the Qwen Community
License 1.0; removing refusals removes a safety behaviour, and what the model writes with it on is your
responsibility.

## Large pages (optional, needs one sign-out)

Not more memory — bigger pages. The 63 GiB of experts are 16.5 million 4 KB pages; with 2 MB pages they are 32
thousand, and the CPU share of every token runs steadier (7.3-7.7 ms per step instead of 7.4-11 on the reference
PC). Windows allows it only for an account with *Lock pages in memory*, and a new right reaches you only at the
next sign-in:

1. run **`enable-large-pages.cmd`** (it asks for admin; works on Windows Home too),
2. **sign out and back in, or reboot** — locking the screen is not enough,
3. `enable-large-pages.cmd -Check` should now say ACTIVE, and `strata.log` shows `large pages (2097152 B)`.

`large pages refused ... error 1314` in the log = the right is not active yet (step 2); `error 1450` = memory is
too fragmented after a long uptime (reboot). Either way the model still runs, on 4 KB pages.
`enable-large-pages.cmd -Revoke` undoes it.

## Claude Code

```bat
set ANTHROPIC_BASE_URL=http://127.0.0.1:8080
set ANTHROPIC_API_KEY=local
set ANTHROPIC_MODEL=strata-nvfp4
set ANTHROPIC_SMALL_FAST_MODEL=strata-nvfp4
claude
```

Each turn re-reads only what is new: measured, a 21,964-token first request (5.8 s), then 209 and 106 new tokens
per tool turn (~0.5 s).

## Folder

| | |
| --- | --- |
| `engine\` | `strata.exe` (Flash-Next), `strata-q4lite.exe` (Qwen4-35B-A3B), `strata-nano.exe` (Mistral 5 Nano), `strata-vision.exe` (the image encoder), NVIDIA cuBLAS (`cublas64_13.dll`, `cublasLt64_13.dll`), `BUILD.json` |
| `serve\` | the server and its chat page |
| `app\host\`, `node\` | the new interface (upstream Strata's app page and its host) and the Node.js that runs it |
| `tools\` | `bundle_model.py` (what `prepare-model.cmd` runs), the updater, and the converters for making a pack yourself (with `third_party\llama.cpp\`, llama.cpp's at its pinned commit) |
| `data\` | the expert-cache profile, the draft vocabulary, `uncensor\` (the censorship switch's vector) |
| `model-files.json` | the files `prepare-model.cmd` downloads: repository, revision, size and SHA-256 of each |
| `docs\NVFP4.md` | accuracy and speed measurements |

**Coming from a bundle before 0.1.41-nvfp4.5** (orca-nvfp4, converted from jpezzulli's ModelOpt checkpoint): that
model was withdrawn - as an agent it did much worse than the original Qwen. `start-server.cmd` still starts it
(with `config\strata-nvfp4.json`) until `prepare-model.cmd` has downloaded the original Qwen; then it starts that.
`models\checkpoint`, `models\pack`, `models\orca-nvfp4.gguf` and `models\mtp` can go afterwards.

License: MIT (see `LICENSE`); third-party parts in `THIRD-PARTY-NOTICES.txt`.
