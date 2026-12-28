# Community benchmark: RTX 3090 24 GB, i7-12700KF, 128 GB DDR4 — Qwen3.8-Flash-Next FP4-Local, 256K fp16 KV

Submitted by @mike07026 in issue #35 (2026-11-23); ported verbatim from the issue text and the
`strata-fp4-local.json` config the reporter posted in the thread. All numbers below are the
reporter's own measurements on their machine, not re-runs by the maintainers.

Measured on 2026-11-24 with `tools/strata_bench.py` (suite 1, 5 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3090, 24 GiB VRAM
- CPU: 12th Gen Intel(R) Core(TM) i7-12700KF (12 cores, 20 threads); installed RAM: 127.8 GiB; storage: KIOXIA-EXCERIA G2 SSD SSD/NVMe; TOSHIBA-RD400 SSD/NVMe; ST640LM001 HN-M640MBB HDD/SATA; INTEL SSDSC2KW010T8 SSD/SATA
- OS: Windows 11 (10.0.26300); GPU driver: 581.80; CUDA (driver supports up to): 13.0
- Strata: project 0.1.61, commit 2572b0e0; engine 0.1.61
- GPU detail (after the run, near idle): power_limit_w=350.00, power_draw_w=309.99, pcie=gen4 x16, pstate=P2, temp_c=66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: **nvidia/Qwen3.8-Flash-Next-FP4-Local**
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --runs 5` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 5 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 5 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 5 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 15 | not measured | 62.8 (53.6-71.3) | 0.50 (0.47-0.62) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 5 | 1996.0 (1952.9-2019.0) | not measured | 2.04 (2.02-2.10) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 5 | 2405.4 (2391.7-2465.3) | not measured | 6.71 (6.54-6.74) |
| agent session, follow-up turns | 14089 (14088-14102) at the last turn | see below | up to 64 | 5 | see below | 68.3 (49.5-90.5) | 2.57 (1.81-2.82) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.3 % (70.3-70.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13213 (13212-13213) new tokens of the files are read once); first turn (nothing cached) first token: 1.68 s (1.62-1.70).

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 382.5 | 1.616 | 35.4 |
| 1 | 4310 | 618 | 3692 | 1329.5 | 2.821 | 50.5 |
| 2 | 5843 | 4373 | 1470 | 810.7 | 1.852 | 49.5 |
| 3 | 9071 | 5906 | 3165 | 1161.0 | 2.771 | 80.5 |
| 4 | 11166 | 9134 | 2032 | 997.3 | 2.083 | 90.1 |
| 5 | 14088 | 11229 | 2859 | 1120.9 | 2.595 | 64.8 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Config used

`strata-fp4-local.json` (saved verbatim from the reporter's comment in issue #35). The reporter notes:
"I use strata-vision.exe from original strata for running vision on the second GPU (1080Ti)".

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 178 s.
