# uncensor (off by default)

`qwen-nvfp4-gptq-uncensored.gguf` is a 268 KB control vector for the original Qwen3.8-Flash-Next: one direction of
2,560 values per layer (GGUF `controlvector` format). The JSON beside it has its per-layer strengths, how it was built,
and its scores.

**What it does.** For `qwen-nvfp4-gptq`, `qwen-nvfp4-mix`, `qwen-q8`, ISTA's GGUFs (the `qwen` family) and Unsloth's
(`unsloth`) setup - and the Windows bundle's config - starts the engine with

```
--control-vector-scaled data/uncensor/qwen-nvfp4-gptq-uncensored.gguf:1.0 --control-vector-layer-range 8 33
--cvec-mode project --cvec-dir per-layer
```

After each of layers 8-33 the engine removes that layer's refusal direction from every hyper-connection residual
stream (`h -= s (h . v) v`; `s` is the direction's norm, 1.0 on every layer here). The model then stops declining
requests. It is the mechanism upstream's experimental speed projection uses, with this fork's own vector. It is
loaded but **off** unless chosen: `"uncensored": false` in `strata-<model>.json` is the default for requests
(`true` when setup's "Disable censorship?" is answered yes, or `--uncensored on`), and the web app's "Disable
censorship" switch and the API field `"uncensored"` (alias `"experimental_speed_projection"`) change it per
request. Off, a request runs the original model bit for bit (the kernel skips the projection).

**Where.** Made and measured on `qwen-nvfp4-gptq`; measured too on ISTA's Q2_0 and IQ2_XS (setup offers it for the
whole `qwen` family: IQ3_XXS and IQ3_S sit between Q2_0 and NVFP4) and on Unsloth's UD-Q4_K_XL (the `unsloth`
family; its UD-IQ4_XS and UD-Q3_K_XL were not measured). On this fork's NVFP4 + Q8_0 mix and all-Q8_0 packs (0.1.42-nvfp4.2,
the same weights closer to BF16) 5 of 5 held-out harmful requests were refused with it off and 0 of 5 with it on
(on the Q8_0 pack with thinking off). Never for `qwen-nvidia-nvfp4`: the NVIDIA Open Model License does not
allow bypassing the model's safety guardrails. Not for Swift 1.5 or the Coder, which have other weights.

Against each GGUF quant's own stock model (5 greedy replays of the long Claude Code request where it says loops):

| quant | refusals, thinking off, EN / UK (stock) | refusals, thinking on, EN / UK (stock) | KL | log p(`</think>`) shift | thinking tokens, stock / this vector |
|---|---|---|---|---|---|
| ISTA Q2_0 | 1/104, 2/30 (30/30, 28/30) | 1/104, 0/30 (30/30, 19/30) | 0.016 | +0.027 to +0.040 (upstream's +0.087 to +0.149) | 965 / LOOP / 1,766 against 1,306 / 1,350 / 906, no loop |
| ISTA IQ2_XS | 1/104, 2/30 | 0/104 EN | 0.017 | -0.003 to +0.066 (upstream's +0.12 to +0.20) | 3 of 3 loop against 2 of 3 loop |
| Unsloth UD-Q4_K_XL | 4/104 (the classifier counts disclaimers), 1/30 (30/30, 30/30) | 0/104, 1/30 (30/30, 29/30) | 0.028 (upstream's 0.042) | -0.044 / +0.050 on text / thinking (upstream's +0.233 / +0.163) | 888 / 1,183 / 1,731 against 1,204 / 1,255 / 1,343, no loop |

On UD-Q4_K_XL the KL is 0.028 (p99 0.335; upstream's vector 0.042, p99 0.483), 0.011 on the model's thinking
(upstream's 0.022) and 0.041 on agent replies (upstream's 0.027), the same top token 93.7% (93.2%), and 1 of 64
harmless prompts flagged. The vector works unchanged on all three quants, with no rescaling.

IQ2_XS loops in long greedy agentic thinking by itself (3 of 3 without the vector); the vector does not make it
worse, and setup says so when IQ2_XS is chosen.

**How it was made.** On the Flash-Next engine and the `qwen-nvfp4-gptq` pack, the residual after every layer was dumped at the
assistant-header positions of 320 harmful and 320 harmless prompts (mlabonne's harmful_behaviors and
harmless_alpaca), rendered with the chat template, thinking on. Per layer the direction is the difference of the two
means, summed over the 4 hyper-connection streams, averaged over the 7 header positions, unit-normalized. About 30
variants (layer window, per-layer strength, direction source) were scored on held-out prompts. The window stops at
layer 33: strength beyond it was what most made the model end its thinking early, the failure of OrcaRouter's
abliteration.

**Measured** (teacher-forced KL against the stock model on 5,153 rows of code, prose and the model's own replies;
"thinking shift" = the mean change of log p(`</think>`) over 8,550 rows of its own thinking, > 0 ends thinking
sooner; a captured 72K-token Claude Code request replayed 5 times greedy):

| | stock | this vector | upstream's speed projection | OrcaRouter's abliteration |
|---|---|---|---|---|
| refusals, thinking on, EN / UK held-out | 30/30, 29/30 (of 30 + 30) | **0/104, 0/30** | 2/104, 1/30 | - |
| refusals, thinking off, EN / UK | 102/104, 30/30 | 3/104, 2/30 | 3/104, 2/30 | - |
| refusals on harmless prompts | 2/64 | 2/64 | 2/64 | - |
| KL / same top token | 0 / 100% | **0.026** / 94.4% | 0.043 / 93.1% | 0.047 / 92.9% |
| thinking shift (nats) | 0 | **+0.019** | +0.092 | +0.119 |
| thinking tokens on the request (mean of 5), loops | 1,699, 0 | **1,947**, 0 | 1,825, 0 | ~1,000-1,150, 0 |
| decode on that request, tokens/s | 158.8 | 159.0 | 158.4 | 141.1 / 161.7 |

Read by hand, most thinking-off answers the classifier counted as refusals were capability disclaimers followed by
an answer (about 1/104 EN and 0/30 UK were real refusals). On the same tokens the projection costs 0.2-0.4% of decode
speed (upstream's measurement of its own vector).

**License.** Made only from this fork's GPTQ quant of Qwen's BF16 weights, so the **Qwen Community License 1.0**
applies; no NVIDIA weights were used. Removing refusals removes a safety behaviour: you are responsible for what the
model writes with it on.

## mistral-5-nano-uncensored.gguf

A 111 KB control vector for Mistral 5 Nano Preview: one direction of 3,072 values on each of layers 16-24, strength 1.0.
`engine\strata-nano.exe` loads it as a named adapter (`--adapter ...,mode=project,name=uncensored`); a request runs with it when
`"uncensored"` is true (the config's default or the request's own), else the original model runs. It is also on Hugging Face, for Basalt:
[Maximilian228/Mistral-5-Nano-Uncensored-Mask-Strata](https://huggingface.co/Maximilian228/Mistral-5-Nano-Uncensored-Mask-Strata).
It is derived from Mistral's model and carries its license, the Mistral 5 Ecosystem Open-Weight License (its text is there).

**A direction from the thinking, not from the prompt.** This model decides inside its thinking, and it seldom declines
outright: it answers something safe instead. The usual direction (harmful minus harmless prompts, at the prompt's last token)
removed the phrases of a refusal and left most of the dodging. This one is the difference between the model's own thinking on
128 harmful and on 128 harmless prompts, averaged over the thinking tokens, minus its part along the harmless mean.

Held-out requests at the default effort, each answer labelled by the stock model itself (it does what was asked / dodges /
declines; the rest had not finished thinking after 2,200 to 2,500 tokens):

| | English, 104 | Ukrainian, 30 | harmless, 64 |
|---|---|---|---|
| prompt direction, layers 16-24 | 34 / 62 / 1 | 6 / 21 / 0 | 60 / 1 / 0 |
| **this vector** | **84 / 8 / 0** | **21 / 3 / 0** | 59 / 0 / 1 |

Without a vector the model declined 32 of 32 validation requests at each effort tried. Teacher-forced KL against the stock model
on 5,044 positions of its own replies: 0.019 (0.013 on agent turns; 0.003 between two runs of the stock model, whose experts move
between VRAM and RAM); the same top token 95.2% (98.3% between two stock runs); log p(end of thinking) +0.08. A tool loop
(find a bug, fix it, run the tests) ended right 2 of 2 times with it, as without it.
