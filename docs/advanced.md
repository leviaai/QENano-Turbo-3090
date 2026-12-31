# Advanced settings

From [QEngine 2.7.3](https://github.com/bpx03/QEngine), only the parts that concern Mistral 5 Nano or the server; "Steering that changes inside a reply" is new in this fork. Where a paragraph names another model, it is about the original.

## Common settings

The settings the two Qwen3.8 models share. The other models take the part of them that their model page lists, and
the start-up log has a `[settings]` line for each one a model ignores ([Feature matrix](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/features.md)).
A value per card is a comma list in GPU order (a short list repeats its last value). The watchdog, the stream
keep-alive and the log file are under [Failure handling](#failure-handling-and-host-memory) and [Server](#server-scheduling-thinking-logs).

| setting | default | what it does |
|---|---|---|
| `server/run.sh <port>` | - | starts the server on `127.0.0.1:<port>`; extra arguments go to `server/app.py` |
| `--model <dir>` (Docker `QE_MODEL`) | `models/Qwen3.8-27B-INT4` | the model directory; the engine is picked from its `config.json` (DeepSeek-V4.1-Flash: the GGUF files; Mistral 5 Nano: `params.json` and `tekken.json`) |
| `QE_DEVICES` (Docker and compose: `QE_DEVICES`, else `QE_GPUS`) | `CUDA_VISIBLE_DEVICES` if set, else every GPU present (`nvidia-smi -L`; `0,1,2` without `nvidia-smi`); Inkling-2-Mini: one card unless set; GLM-5.3-Flash uses up to 4 (of more, the first 4; 4 cards are untested by me); DeepSeek-V4.1-Flash takes 3, or 2 or 4 with [`DSV4_NC`](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/advanced.md#deepseek-v41-flash); Mistral 5 Nano one to four, each number with a [build of its own](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/build.md#build) ([one card](models/mistral-5-nano.md#one-card): Linux only); Muse Glimmer 1.5 takes those of the listed cards that help, at most 3 | physical GPU ids, e.g. `0,2` |
| `--max-ctx` | `262144` | context per conversation (`256K`, `512K`, `1M` accepted); above 262,144 turns on YaRN RoPE scaling (factor context / 262,144; Flash-Next also needs `FLASH_KV=ram`; 27B: up to what the VRAM pool holds, 1,232,896 tokens on 3 cards and 623,616 on 2 with the defaults (16 slots; with `QE_MAX_SEQS=32` 1,075,200 and 417,792); `QE_KV_BITS=4` raises it) |
| `--lsa` / `QE_LSA=auto` | off | 27B: sparse attention for long prompts (opt-in, lossy): 512K prompts about 2x faster, 1M about 3x, decode at 1M 2x. The released index map (Prefrontal AI, Apache-2.0) is downloaded on the first start into `~/.cache/qengine/lsa` (Docker: the `qengine-cache` volume); offline without it the server runs with full attention. `--lsa MAP` / `QE_LSA=MAP` takes a map file ([docs](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/advanced.md#sparse-attention-for-long-prompts-opt-in)) |
| `--think` | `1` | thinking on by default (a request's `chat_template_kwargs.enable_thinking`, or a top-level `enable_thinking`, wins) |
| `--reasoning-effort` / `QE_REASONING_EFFORT` | the template's (`xhigh`) | default effort: `xhigh`, `high` / `max` (= `xhigh`), `medium`, `low`, `minimal` (= `low`), `none` (thinking off). Qwen4-35B-A3B: its template's levels `xhigh`, `high` (its default), `low` and `off` (thinking off); `medium` = `high`, `max` = `xhigh`, `minimal` = `low` |
| `--thinking-budget` / `QE_THINKING_BUDGET` | `0` (off) | default thinking budget in tokens, or one per effort (`low:4096,medium:16384,xhigh:32768[,default:N]`) |
| `QE_THINK_TAIL` | `auto` | room kept for the answer: 1/8 of `max_tokens` but at least 512 tokens and at most half of `max_tokens` (64 to 2048 tokens); a number; `0` = off |
| `QE_THINK_LOOP_GUARD` | Qwen4-35B-A3B `1`, the other models `0` | inside the thinking, a cycle of 2 or 3 tokens repeated 4 times in a row, or one token repeated 8 times in a row, where every token holds a letter and the cycle holds at least 2 letters (any script), gets the same close as a thinking budget (with its own wrap-up sentence), and the model goes on to its answer; a run whose text also stands in the request's prompt (a quoted hash, key or sequence) is not counted while the prompt holds as many copies; one log line per close (`[think] loop guard: request ...`); `0` = off, `1` = on (since 2.6.0 on by default for Qwen4-35B-A3B only, the one model that looped) |
| `--empty-retry` / `QE_EMPTY_RETRY` | `2` | resample a non-streamed empty reply up to N times; `0` = off |
| `--vision` | `0`; Muse Glimmer 1.5 `1` | `1`: image input (Docker: the `vision` image; Muse Glimmer 1.5 reads images and videos in the standard one too) |
| `--temperature`, `--top-p`, `--top-k`, `--min-p` | model card, per mode: `1.0`, `0.95`, `20`, `0` thinking; `0.7`, `0.80`, `20`, `0` non-thinking | sampling defaults for requests that send none; a set value applies to both modes. `0` is a value: `--top-k 0` = no top-k cut, `--top-p 0` = greedy ([sampling](api.md#api)) |
| `--presence-penalty` / `QE_PRESENCE_PENALTY` | model card, per mode: `0` thinking, `1.5` non-thinking | presence penalty for sampled requests that send none; a set value applies to both modes |
| `--frequency-penalty` / `QE_FREQUENCY_PENALTY` | `0` | frequency penalty for sampled requests that send none |
| `--logit-bias-file` / `QE_LOGIT_BIAS_FILE` | none | JSON file `{"token id": bias}`: the default [`logit_bias`](api.md#api) of every request, on both APIs (`-100` bans a token); a request's own map wins token by token. A file with a wrong id or value stops the start with a message ([example](#ban-a-script-or-other-tokens-logit_bias)) |
| `--served-name` | per model | the model id in the API |
| `--host`, `--port`, `--metrics-port` | `127.0.0.1`, `8080`, `9393` | where the API and the monitoring listen (`--metrics-port 0` = off) |
| `QE_PORT`, `QE_METRICS_PORT` (Docker) | `8080`, `9393` | the ports the API and the monitoring listen on inside the container (publish them with `-p`) |
| `QE_STEERING` (Docker) | `0` | `1`: the included steering vector is the default; `<name>`: that vector |

### One name on every model

Since 2.5.0 the main settings have the same name on every model that has the function. Each model's own name keeps
working; when both are set, the model's own name wins and the start-up log says so. The line
`[settings] common names for ...` shows what was set.

| setting | what it does | default | the model's own name |
|---|---|---|---|
| `QE_MAX_SEQS` | the most conversations at once; GLM-5.3-Flash and DeepSeek-V4.1-Flash serve them in turns | 27B `16`; Flash-Next `32` on 3 cards of 22 GiB or more, else `16`; Qwen4-35B-A3B `32` on 1 or 2 cards of 24 GB, else `16`, small cards `4` or fewer; gpt-oss-120B `8` (`4` with a context below 32,768); GLM, DeepSeek, Inkling `8`; Mistral 5 Nano `32`; Muse Glimmer 1.5 `16` | Flash-Next and Qwen4 `FLASH_MAX_SEQS`, gpt-oss `GPTOSS_SLOTS`, GLM `GLM_CONVS`, Inkling `INK_SLOTS`, DeepSeek `--max-active`, Mistral 5 Nano `M5_SLOTS`, Muse Glimmer 1.5 `GLIMMER_SLOTS` |
| `QE_KV_ARCHIVE_GB` | host RAM for idle conversations, in GiB; `0` = off (DeepSeek then also serves one request at a time) | 27B, Flash-Next, Qwen4, Mistral 5 Nano: set by the host's RAM ([below](https://github.com/bpx03/QEngine/blob/v2.7.3/docs/advanced.md#archive-default)); DeepSeek `32`; gpt-oss, Inkling `128`; GLM 32 GB (29.8 GiB); Muse Glimmer 1.5 35 % of the RAM; less on machines short of RAM | Flash-Next and Qwen4 `FLASH_KV_ARCHIVE_GB`, GLM `GLM_ARC_GB`, Muse Glimmer 1.5 `GLIMMER_HOST_GB` (all three in GB of 10^9 bytes), DeepSeek `--archive-gib` |
| `QE_KV_BITS` | `4` = the 4-bit KV cache; 27B, Flash-Next, Qwen4 only | `8` | Flash-Next and Qwen4 `FLASH_KV_BITS` |
| `QE_COMM` | transfer path between the cards during prompts: `auto`, `p2p`, `ce`, `host` (also `pull`, `push`); 27B, Flash-Next, Qwen4 and Mistral 5 Nano only | `auto` | Flash-Next and Qwen4 `FLASH_COMM` |

<a id="archive-default"></a>**Archive size by default (27B, Flash-Next, Qwen4, Mistral 5 Nano).** Without
`QE_KV_ARCHIVE_GB` the archive's size comes from the host's RAM. At start the engine plans its host memory: the reserve
for the system, the server process, what the model itself keeps in RAM (pinned buffers, Flash-Next's experts and n-gram
table, a KV pool in RAM) and a free margin. The archive gets a third of what is left after that and after the pinned
system prompts. It never gets less than the old fixed size (27B 32 GiB, Flash-Next and Qwen4 48 GB, Mistral 5 Nano
128 GiB) when that still fits. On a small machine it gets whatever is left. The other two thirds stay free for the page
cache (model files, the next model you load) and for a second server on the same machine. The start-up line
`host RAM plan: ...` shows the size, for example on a 256 GB machine with 3 cards:

| model | archive | on a 64 GB machine | on a 512 GB machine |
|---|---|---|---|
| Qwen3.8-27B | 64.5 GB | under 32 GB | about 145 GB |
| Qwen3.8-Flash-Next | 50.6 GB | about 18 GB | about 130 GB |
| Qwen4-35B-A3B (2 cards) | 65.6 GB | about 20 GB | about 145 GB |
| Mistral 5 Nano | 137.4 GB (128 GiB) | about 45 GB | about 155 GB |

A set `QE_KV_ARCHIVE_GB` (or `FLASH_KV_ARCHIVE_GB`) is used as it is, with a warning when it does not fit. Either way
the archive stays below `MemAvailable` minus the margin while it fills ([host RAM safety](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/advanced.md#host-ram-safety)).

Before 2.5.0 these four names did nothing on Flash-Next and Qwen4. If one of them is set for all your models, it now
takes effect there too. A common name never keeps a model from starting. A value that is too high for
the model or the card is lowered, or the automatic choice stays, and one `[settings] warning:` line shows what was wanted,
what is used and why:

- `QE_MAX_SEQS`: a number at or below the automatic one is always honoured. Flash-Next and Qwen4 take 1 to 32 on cards of
  22 GiB or more. Above 16 that needs 16 GiB free on every card at the start (18 GiB with one card), and not `FLASH_KV=ram` or
  `FLASH_CTX_FIT=0`; more conversations can leave a shorter context when `--max-ctx` is very long. GLM and DeepSeek take 1
  to 64. Everywhere else (small cards, gpt-oss, Inkling) the automatic number is the most you get. In the pipeline modes it is
  at most 16.
- `QE_KV_ARCHIVE_GB`: at most the host's RAM minus 8 GiB (minus 5 % on large machines), shared by the replicas. On Windows
  Flash-Next and Qwen4 take only `0`. gpt-oss and Inkling cap the archive as it fills.
- `QE_KV_BITS` and `QE_COMM`: a value the model doesn't know keeps the default; so does `QE_COMM` on four or more cards with
  `FLASH_KV=ram`.

To set an exact value, use the model's own name; it is never changed. The 27B reads the `QE_` names itself, so there they are
exact. With `--replicas` on Qwen4 the values count for each replica. The old DeepSeek server (`QE_DSV4_LEGACY=1`) doesn't read the common names. The VRAM kept free per card has no common name, because the models count it differently: the 27B's
`QE_RESERVE_GB` (default 1.5) includes the memory for later work buffers, Flash-Next's and Qwen4's `FLASH_EC_MARGIN_MB`
(default 256) has that added on top.

### Ban a script or other tokens (`logit_bias`)

Qwen4-35B-A3B sometimes puts single Chinese characters into German or Portuguese answers. If your deployment never needs them, ban every token that can
write one. This script makes the list from the model's tokenizer; change `RANGES` for another script:

```python
# ban_script.py MODEL_DIR OUT.json: every token that holds a Han character, or the first bytes of one
import json, sys
from tokenizers import Tokenizer

RANGES = [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF)]  # Han; Hangul: (0xAC00, 0xD7A3)
starts = {chr(c).encode()[:n] for a, b in RANGES for c in range(a, b + 1) for n in (1, 2, 3) if n < len(chr(c).encode())}
keep = [*range(33, 127), *range(161, 173), *range(174, 256)]  # byte-level BPE: how the vocabulary spells each byte
byte = {chr(b): b for b in keep}
byte.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in keep)})

tok = Tokenizer.from_file(sys.argv[1] + "/tokenizer.json")
special, bans = tok.get_added_tokens_decoder(), {}
for text, i in tok.get_vocab().items():
    if i in special:
        continue
    raw = bytes(byte[c] for c in text)
    if any(a <= ord(c) <= b for c in raw.decode("utf-8", "ignore") for a, b in RANGES) or any(raw[-n:] in starts for n in (1, 2, 3)):
        bans[str(i)] = -100
json.dump(bans, open(sys.argv[2], "w"))
print(len(bans), "tokens banned")
```

```
python3 ban_script.py models/Qwen4-A-KF han.json        # 55,663 tokens banned
server/run.sh 8080 --model models/Qwen4-A-KF --logit-bias-file han.json
```

The list has to hold the byte pieces too: without them the model can spell a banned character from its bytes.

Measured on Qwen4-35B-A3B A-KF (two RTX 3090, December 18, 2026), thinking on, the same 20 German prompts: 17 of 20 answers with Chinese characters
without the list, 0 of 20 with it; ten Portuguese prompts: 5 of 10 and 0 of 10. Over 80 German, Portuguese and English replies per side, no reply looped
and 2 hit `max_tokens`, with the list and without.

Speed with the list as the server default, 512-token replies: one card 270 tok/s at one conversation and 613 at four (272 and 608 without the list), two
cards 367 and 830 (371 and 841), at most 1.3 % less. Sent with every request instead, the 1 MB list cost 2 to 5 %, so use the file for a list this long.

The list stops the characters, not the mixing of languages: sometimes an English word stands where a Chinese one would have been. A request that has to
write Chinese sends those ids with `0`, or goes to a server without the list.

### Server: scheduling, thinking, logs

| setting | default | what it does |
|---|---|---|
| `--prefill-chunk` | `2048` (Flash-Next with copy-bound prefill passes: `4096`; Mistral 5 Nano `8192`; Muse Glimmer 1.5 `2048`, on one card `1024`, and `8192` while no reply is running) | prompt chunk (tokens) between decode bursts of the running conversations (`0`: a prompt is prefilled at once) larger chunks finish cold long prompts sooner when many arrive at once (most with experts in host RAM, where every pass brings the experts over the link again), at the cost of longer pauses for the conversations decoding on the same card: e.g. 0.28 s at 2048, 0.52 s at 8192, 0.96 s at 16384 in a community 24 GB replica run. The default favours interactive use; batch-style agent loads can use 8192 |
| `--prefill-chunk-idle` | Flash-Next `4096`, gpt-oss-120B and Inkling-2-Mini `10240`, others = `--prefill-chunk` | chunk while nothing else decodes or waits |
| `--prefill-share` | `0.5` | share of the GPU time running conversations keep while another prompt is prefilled (27B and Flash-Next on 3+ cards: the upper bound of the queue-aware split) |
| `--prefill-share-min` | 27B and Mistral 5 Nano `0.10`, Muse Glimmer 1.5 on two and three cards `0.10`, Flash-Next `0.10` (TP mode on 3+ cards), else = `--prefill-share` | queue-aware split: the running conversations' floor share over the last 2 s, and the lower bound of their share by head count while a long prompt is prefilled; Flash-Next (shared prefill batches): while the prompts to prefill next are short, the running conversations get this share after every pass, and requests that arrive meanwhile join the next shared batch. Equal to `--prefill-share` = the fixed split of 1.3.6 and earlier (also Flash-Next on 2 cards and in mode B, not measured there) |
| `--prefill-short` | `4096` | queue-aware split: a prompt with at most this many tokens to prefill counts as short (27B: its passes run back to back with one decode step between them, and it may start between the chunks of a longer one; Flash-Next: the fixed `--prefill-share-min` window after every pass) |
| `--park` | 27B `1`; Flash-Next `1` on 3+ cards in `tp` mode; else `0` | when more requests are open than there are decode seats and the seats are full, a reply gets its first token from one of the `--park-reserve` seats kept for prompts and is then parked in host memory (its KV rows and recurrent state, plus the next step's drafts; it resumes bit-identical, greedy and sampled replies alike), resuming oldest first when a decode seat frees; `0`: such requests wait for a seat before their prefill, as in 1.3.6. Not for replies with structured output, logprobs, images or a tool-choice ban (27B: nor steering). Flash-Next: parked replies hold at most 3/4 of the host archive (`FLASH_KV_ARCHIVE_GB`); past that a reply waits for a seat as before |
| `--park-reserve` | 27B `2`, Flash-Next `4` | seats kept for prompts while replies are parked (`--park`); Flash-Next's prompts on them share prefill passes |
| `--prefill-aging` | `4000` | queue order: least prefill work first; every second of waiting counts as this many tokens |
| `--burst-wait` | `5` | ms an idle server waits after the first request of a burst (at most 30 ms), so the burst shares one prefill batch; `0` = start at once |
| `--preempt-max` / `--preempt-min` | `1024` / `8192` (Flash-Next with `--long-share` on: `8192` / not used; 27B with the queue-aware split: `--prefill-short` instead, `--preempt-max 0` still turns cut-ins off) | a queued request with at most this many tokens to prefill starts between the chunks of a prefill with at least `--preempt-min` tokens left |
| `--long-share` | Flash-Next with copy-bound prefill passes: `0.5`, else `0` | Flash-Next shared prefill batches: a request with up to `--preempt-max` tokens to prefill (a tool result of a cached conversation) joins the next batch at once, and the longest prompt in flight keeps this share of the batch rows, so its time grows at most about 2x while others keep cutting in. A request that cannot join (too large, images) and has waited `--backfill-wait` seconds stops new joins until it starts. `0` = the older rule (cut-ins up to 1024 tokens, once per `--preempt-min` tokens of the long prompt) |
| `--backfill-wait` | `30` | seconds a request that does not fit the pool lets smaller ones start first; `0` = strict order |
| `--pause-wait` | `3` | seconds a request that does not fit the pool waits before it pauses the most recently admitted decoding conversations (never while one is paused already: that one resumes first) |
| `--fill-passes` | `0` | Flash-Next shared prefill batches with `--long-share` on: `1` = the other prompts in flight take each batch first, oldest first, and the longest prompt fills the rest of every pass, keeping at least `--long-share` of its rows; `0` = the long prompt gets whole passes while it is owed its share (measured better for short appends) |
| `--main-bonus` | ignored | removed (no main-thread priority); still accepted so old command lines start, with a one-line note |
| `--main-agent-re` / `QE_MAIN_AGENT_RE` | auto | regex for the main agent thread (system prompt or tool names); a label for logs and `/api/stats`, no scheduling effect |
| `--bg-archive` | `64` | MB per GPU per step of archiving idle conversations while the server is idle; `0` = archive only when a slot is taken |
| `--sort-tools` | `1` | render tools sorted by name with sorted JSON keys (`0`: the client's order) |
| `QE_TOOL_BAN` | `1` | `tool_choice: none` bans the tool-call token in the normal decode path; `0` = the constrained mask path as before (only for debugging) |
| `QE_TOOL_THINK_BAN` | `1` | Qwen4 / Flash-Next: `tool_choice` required / named replies think under a token ban in the normal decode path and get the call header as forced tokens; `0` = masks through the thinking and the header as before (only for debugging) |
| `FLASH_LP_BATCH` | `1` | Qwen4 / Flash-Next (`tp`): a `logprobs` reply without structured output decodes inside the batched step with its drafts, its rows reduced on the GPU (top 64 per card and the log-sum-exp); `0` = it steps alone, one token per step, as before (only for debugging) |
| `FLASH_STOP_AHEAD` | `1` | Qwen4 / Flash-Next: a reply with stop sequences keeps the batched lookahead on every step except one in which a stop may begin (the check covers every draft the next step verifies, long lookup drafts included); `0` = no batched lookahead for such a reply, as before (only for debugging) |
| `FLASH_CON_BATCH` | `1` | Qwen4 / Flash-Next: a structured-output (grammar) reply decodes inside the batched step with the other conversations, its masks applied to its own rows; `0` = it steps alone as before (only for debugging) |
| `QE_FORCED_CLOSE_BATCH` | `1` | when a reply reaches its thinking budget, the server hands the closing tokens (`</think>` and what follows) to the engine as forced tokens of the normal batched step instead of stepping that reply alone; `0` = the old one-reply path (only for debugging) |
| `FLASH_FORCE_BATCH` | `1` | engine side of the above (Qwen4 / Flash-Next): forced tokens ride in the batched step; `0` = refuse them, the server falls back to the old path |
| `FLASH_CUT_AFTER` | `1` | Qwen4 / Flash-Next: a `tool_choice` required / named reply ends its decode step at the model's own `</think>` (rows verified past it are undone) so the call header can follow as forced tokens; `0` = the masked path through the thinking (only for debugging) |
| `QE_EFFORT_BY_MODEL` | unset | `name=effort,...`: requests that name such a model think at that effort whatever they send, e.g. `qe-off=none,qe-low=low` for llama-swap aliases of one server; other names keep their own setting |
| `QE_SAMPLING_THINKING` / `QE_SAMPLING_NON_THINKING` | unset | sampling defaults per mode, e.g. `temperature=0.6,top_p=0.95,top_k=20`; values a request sends win |
| `QE_LOG_EFFORT` | unset | log which thinking setting each request resolved to |
| `QE_JSON_WS` | auto | JSON layout structured output allows: schemas that name their properties get the compact `json.dumps` layout (`", "` / `": "`, no free whitespace), free-form objects any whitespace; `compact` or `flexible` forces one layout for every schema |
| `QE_JSON_UESC` | `none` | `\uXXXX` escapes in structured-output strings: `none` = no `\u` escapes (the model writes the UTF-8 character), `all` = any escape (valid JSON, but escaped non-ASCII text costs about 2x the tokens), `control` = llguidance's default (for reference only) |
| `--drop-empty-turns` | Flash-Next `1`, 27B `0` | leave earlier reasoning-only assistant turns out of the prompt |
| `--merge-system` | Flash-Next `1`, 27B `0` | merge several leading system messages into one |
| `--mtp-k` | 27B `7`, Flash-Next `3` | most MTP drafts per step (adaptive below that); on Flash-Next and Qwen4-35B-A3B more than 3 also needs `FLASH_MTP_K` |
| `--loop-guard-tokens` | `600` | end a reply whose last N tokens are one short fragment repeated; `0` = off |
| `--loop-guard-turns` / `QE_LOOP_GUARD_TURNS` | `3` on Qwen4-35B-A3B, `0` on the other models (since 2.6.0) | cross-turn loop guard after N turns that repeat earlier (reply, tool result) turns, one call or a cycle (tool calls must match exactly, ids included, a shell call's `description` ignored; results must be the same non-empty text, in full); guarded at N, 2N and 4N turns, then every 24 turns; `0` = off, else 2 to 24 (the flag with another value stops the start, the env value warns and keeps the model's default) |
| `--loop-guard-think` / `QE_LOOP_GUARD_THINK` | `2048` | a guarded turn of a request without thinking is generated with reasoning on, at most N reasoning tokens on top of `max_tokens` (stop sequences apply to the answer only); `0` = off |
| `--loop-guard-penalty` / `QE_LOOP_GUARD_PENALTY` | `1.5` | presence penalty of a guarded turn (2.0 from twice the turn count) |
| `--loop-guard-note` / `QE_LOOP_GUARD_NOTE` | `1` | append a short server note to the latest tool result of a guarded turn; `0` = off |
| `QE_GEN_TURNS_TOKENS` | `8000000` | token ids of recent generated turns kept (about 32 MB), so an old turn that holds a real control token tokenizes the same when the client resends it, instead of being prefilled again |
| `QE_PROMPT_KEEP` | `1` | the server keeps the messages of the latest conversations and what it made of them (up to about 128 MB of messages and 128 MB of finished prompt text), so a new turn is prepared from its new messages only, not from the whole history again. It saves milliseconds per turn in long conversations; the prompt and its tokens are the same. The finished text is kept for the chat templates the server knows; any other template is rendered whole each time. `0` = every request is prepared from the start, and `QE_PROMPT_THREAD` is off too |
| `QE_PROMPT_THREAD` | `1` | a request with more than 32 KB of new text is prepared in a thread of its own, so the replies of other conversations go on streaming meanwhile. `0` = it is prepared in the server's main loop |
| `QE_GC_FREEZE` | `1` | after the start, Python's garbage collector no longer looks through the objects that stay for good; its full passes stopped everything for 25 to 31 ms on my machine. `0` = as before |
| `QE_TURN_KEY_CANON` | `1` | a resent assistant turn finds its generated tokens even when the client re-serialized its tool-call `arguments` with the keys in another order (values must be unchanged), so the reply is not prefilled again; the diag log calls such a turn `REPLY_REORDERED` (`REPLY_CHANGED` when the text really differs). `0`: the turn must come back in the generated key order |
| `QE_THINK_WRAP` | the default sentence | the wrap-up sentence before a forced `</think>` |
| `QE_STATS_LOG` | `1` | per-request statistics lines; `0` = off |
| `QE_DIAG_LOG` | `~/.local/state/qengine/diag.log` | file of anomalies worth a look (the server's own reply prefilled again, a reply sent back different from what was generated, tool calls without their required arguments), also printed to the log; full texts go to `raw/` next to it; an empty value (`QE_DIAG_LOG=`) turns the file off, the lines still go to the log |
| `--log-file` / `QE_LOG_FILE` | `auto` (`~/.cache/qengine/logs/<name>.log`) | persistent log path; `--log-file ''`, or the value `0`, `off` or `none`, turns it off (an empty `QE_LOG_FILE` counts as unset: the log stays on) |
| `--log-mb` / `QE_LOG_MB` | `64` | size before the log is rotated (3 old files kept) |
| `--stats-file` | `~/.cache/qengine/stats.json` | all-time monitoring totals |
| `--metrics-host` | `127.0.0.1` | address the monitoring port listens on (the Docker image sets `0.0.0.0` inside the container) |
| `--engine-lib` / `QE_LIB` | `build/libqengine.so` (27B), `build/libqflash.so` (Flash-Next), `build/libqglm.so` (GLM-5.3-Flash), `build_gptoss/libqgptoss.so` (gpt-oss-120B), `build_srv/libqinkling.so` (Inkling-2-Mini), `build_mistral5/libqmistral5.so` (Mistral 5 Nano; `build_mistral5_1/`, `_2/` or `_4/` with one, two or four cards), `build_glimmer/libqglimmer.so` (Muse Glimmer 1.5); DeepSeek-V4.1-Flash: `QE_DSV4_LIB` | the engine shared library to load |
| `--disk-cache DIR`, `--disk-cache-gb`, `--persist-idle` | off, `200`, `120` | persistent prompt cache (both models; Flash-Next: see [Disk cache](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/advanced.md#disk-cache)), its size, and the idle seconds before live conversations are saved; on the 27B, steered conversations are not saved, and a conversation attached to a shared system prompt (`QE_SHARE_PREFIX=1`, the default) is saved with that system prompt in its own file (each file restores alone; it is larger by the system prompt's rows: 0.41 GB for a 7K-token system prompt on one card, so a 7K-token conversation file is about 0.75 GB). `--disk-eager` writes after every reply (see [Disk cache](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/advanced.md#disk-cache)). The flag also moves the start-up cache there. `QE_DISK_CACHE` alone (without the flag) turns the 27B's persistent prompt cache on in that directory (size `QE_DISK_CACHE_GB`, `200`); on Flash-Next it moves only the start-up cache |

**Set by the server, do not set by hand.** The server passes these to the engine processes it starts; a value of your
own breaks that hand-over:

| variable | set by | what it carries |
|---|---|---|
| `FLASH_PAR_FALLBACK` | the engine, when it restarts itself in another parallel mode (Flash-Next, Qwen4-35B-A3B) | why it restarted: `tp` could not start (restart in `pp`), or D3 ended off at the first start (restart in plain TP2) |
| `FLASH_NGRAM_FD` | `--replicas` | the n-gram table pages all engines of the set map and share instead of each pinning its own copy |
| `QE_REPLICA_ID` | `--replicas` | the engine's index in the set |
| `QE_REPLICA_SHARE` | `--replicas` | how many engines share the host: each plans that share of the host-RAM budgets |

Per-request statistics lines, e.g.:

```
[stats] SpecDecoding metrics: Mean acceptance length: 3.21, Accepted throughput: 99.80 tokens/s, Drafted throughput: 131.20 tokens/s, Accepted: 482 tokens, Drafted: 634 tokens, Avg Draft acceptance rate: 76.0% (MTP 401/517, lookup 81/117, 150 steps)
[stats] prompt eval time =     412.31 ms /  8192 tokens (    0.05 ms per token, 19868.31 tokens per second)
[stats]        eval time =    4829.10 ms /   632 tokens (    7.64 ms per token,   130.87 tokens per second)
```

Drafts count MTP and lookup drafts; the mean acceptance length is tokens per verify step. The prompt line counts the
tokens actually computed (cached prefix tokens excluded).

`/api/stats` counters (monitoring port): `version` and `build` (the release, e.g. `1.3.4.2`, and the engine's build hash;
since 1.3.4.2, shown in the qetop and dashboard headers), `thinking` (`requests_with_budget`, `forced_budget`, `forced_max_tokens`,
`forced_failed`, `empty_replies`, `empty_stop`, `empty_length`, `empty_after_forced_close`, `empty_retried`,
`empty_retry_recovered`, `empty_retry_exhausted`; since 1.3.4.3 `budget_default` (the `--thinking-budget` number or
per-effort map), `effort_rules` (how the chat template names efforts) and `budget_from` (thinking replies per budget
source: `request`, `effort:<level>`, `default`, `off`, `none`; an empty-reply retry counts again)), `history_drops` (reasoning-only turns left out; since 1.3.4.2, earlier `history`), `parallel` (Flash-Next
mode, reason, probe numbers), `graphs` (Flash-Next cached CUDA graphs per card: `est_mb`, `peak_mb`, `budget_mb`,
`budget_evictions`, `evicted`, `too_big`, `oom`, `eager`, `pf_eager` (prompt steps run without a graph because their
shape did not come back within `FLASH_PFGRAPH_WINDOW`), `pf_noroom` (prompt steps without a graph because the decode
graphs keep the room); a fast-growing `budget_evictions` under steady traffic means
`FLASH_GRAPH_MB` is too small for the working set).

### Failure handling and host memory

| setting | default | what it does |
|---|---|---|
| `QE_HANG_S` | `180` | no scheduler progress for this long: open requests fail at once, new ones are refused, diagnostics, exit 75. Also active during a shutdown, with twice the time. A process paused for longer (`docker pause`, SIGSTOP) also exits when it resumes. `0` = off |
| `QE_SSE_KEEPALIVE` | `10` | streamed replies (OpenAI and Anthropic APIs, every model): after this many seconds without an event the server sends a keep-alive, the SSE comment `: keep-alive` (OpenAI) or a `ping` event (Anthropic), so proxies and clients with a read timeout keep a stream whose request is queued, prefilled or waits for its turn (GLM / DSV4 time slicing), also while the reply's text is held back (a tool call being generated, hidden reasoning). Non-streamed replies send nothing until the end. `0` = off (for clients that parse every line as JSON) |
| `QE_HANG_DIAG_S` | `30` | time the watchdog gives its diagnostics (stacks, `nvidia-smi`) before the exit |
| `QE_HANG_PERSIST_S` | `3600` | watchdog limit while conversations are saved to `--disk-cache` |
| `QE_HANG_PREFILL_TPS` | `250` | DeepSeek-V4.1-Flash: an engine call that may prefill gets `QE_HANG_S` plus its tokens at this rate before the watchdog acts (a 262K-token prompt: about 20 min) |
| `QE_DISK_FLUSH_S` | `600` | Flash-Next `--disk-cache`: how long the exit waits for the files in the queue |
| `QE_EXIT_HOOK_S` | `5` | on a fatal engine error, the time the server gets to send the open requests their error |
| `FLASH_RUN_TIMEOUT_S` | `120` | Flash-Next engine step monitor; off by itself under `ncu`, `nsys`, `compute-sanitizer` or a debugger unless set; `0` = off |
| `QE_GRAPH_RESERVE_MB` | `128` | 27B: VRAM per card kept for CUDA graphs. When another process takes all free VRAM, the engine uses it instead of stopping; `0` turns it off |
| `QE_START_RETRY_S` | `60` | how long a start refused for lack of room waits for a running conversation to finish; then it ends with an error |
| `QE_NO_ROOM_S` | `10` | how long a queued request that fits nowhere waits with nothing running (27B: the KV pool shrank because another process took VRAM); then it ends with an error, and the server keeps serving; `0` = no deadline |
| `QE_NO_PROGRESS_STEPS` / `QE_NO_PROGRESS_S` | `64` / `10` | a conversation without a token for this many steps and seconds (not paused) fails with an error; either `0` = off |
| `QE_GPU_LOCK_WAIT_S` | `60` | 27B and Flash-Next (the other engines take no GPU lock): at start, wait for a previous engine that is still exiting, also one in another container (the old name `FLASH_PIN_WAIT_S` is still read when this one is not set); `0` = fail at once |
| `QE_ALLOW_SHARED_GPU` | `0` | 27B and Flash-Next: `1` skips the one-engine-per-GPU lock (`~/.cache/qengine/locks/`); GLM-5.3-Flash, DeepSeek-V4.1-Flash, gpt-oss-120b and Inkling-2-Mini take no lock |
| `QE_COLL_TIMEOUT_MS` | `20000` | 27B and Flash-Next: every wait of a GPU for another card's data (all-reduces, exchanges) is bounded (GLM-5.3-Flash: its prefill all-reduces only; its decode all-reduce waits are not bounded by this setting); past this many ms the process stops with `qengine: collective timeout: GPUx (rank r) waited ... s in ...` and exits with code 75. Raise it (e.g. `120000`) to see whether a stall clears on its own; `0` = off |
| `QE_LOG_ASYNC` | `1` | Flash-Next: the engine's log lines go to a memory buffer and a writer thread passes them on to stdout / stderr, so a slow log reader (a stalled `tee`, a rate-limited journal) never holds up a GPU step; before this, such a stall could end the process with a collective timeout at a slot hand-off ([#32](https://github.com/bpx03/QEngine/issues/32)). On every exit path, including a crash signal, the buffered lines are written out first (at most 5 s when the reader takes nothing). `0`: plain blocking writes (off-switch) |
| `QE_LOG_BUF_MB` | `64` | with `QE_LOG_ASYNC=1`: buffered log bytes per stream while the reader is behind; past this, lines are dropped and counted (`[qengine] log: N bytes dropped`) |
| `QE_UNPARK_CHUNK` (27B) / `FLASH_UNPARK_CHUNK` (Flash-Next) | `4096` | a parked reply whose held copy is gone (rare: the copy could not be written) prefills the rest of its conversation in pieces of this many tokens, and the other requests run between the pieces |
| `QE_PIN_WAIT_S` (27B) / `FLASH_PIN_WAIT_S` (Flash-Next) | `60` | at start, pinning host memory that finds none free (e.g. right after a crash, while the previous process's memory is still held) is retried for this many seconds, with the largest processes in the log, before it fails (`FLASH_PIN_WAIT_S` is also the old name of `QE_GPU_LOCK_WAIT_S`) |
| `QE_CORE_DUMP` | `0` | `1` keeps core dumps of a crash (off: writing the core of a process with tens of GB of pinned memory took minutes and held the GPUs); a crash prints native and Python stacks to the log either way. In the Docker image too: its init (tini) keeps the server from being PID 1. Where the core goes is the host's `kernel.core_pattern` (a file path there is a path inside the container); the container's core limit must allow it (Docker's default usually does; otherwise `--ulimit core=-1`) |
| `FLASH_FATAL_BT` | `1` | every model (since 2.1; earlier releases: Flash-Next and Qwen4 only): on a fatal signal (SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT) the engine prints `qengine: fatal signal ...` with the faulting address, the engine job in progress and a native backtrace of the faulting thread, then Python's own handler prints the Python stacks. `0` leaves only the Python stacks |
| `QE_MEM_MARGIN_GB` | max(8, 5 % of RAM) | while serving: free RAM (`MemAvailable`) the archives keep; below it they stop growing and give memory back. The host-RAM plan at start also leaves it free when the archive and the pinned prefixes are full, so a full archive does not push the host into swap |
| `QE_MEMP` | `1` | both models: the runtime host-memory pressure response ([Host RAM safety](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/advanced.md#host-ram-safety) below). A background thread watches the kernel's memory pressure (`/proc/pressure/memory`), the swap-in rate and `MemAvailable`; under pressure the engine gives memory back in stages, one log line each (`host memory pressure: stage N (...)`), and returns to normal slowly once the host stays calm. `0` = off (only the `MemAvailable` margin acts, as in 1.3.6) |
| `QE_MEMP_MAX_STAGE` | `5` | the deepest stage the response may reach: 1 hold growth, 2 free archive slabs back, 3 shrink the archive, 4 drop pinned prompts, 5 (Flash-Next) unpin the n-gram table (rows from the page cache, as the start-up fallback; it stays there until the next start). 27B stops at 3 |
| `QE_MEMP_SOME_PCT` / `QE_MEMP_FULL_PCT` | `10` / `5` | pressure thresholds: share of time at least one task (some) or every task (full, the faster escalation) waited for memory over the last ~1 s / 10 s. They count only while free RAM is within `QE_MEMP_RECOVER_GB` of the margin (the kernel's figure is host-wide: another program re-reading files on a roomy host is not a reason to shed) |
| `QE_MEMP_SAMPLE_MS` | `1000` | how often the pressure response reads its counters (at least 50) |
| `QE_MEMP_SWAPIN_MBS` | `8` | swap-in rate (MB/s) that counts as pressure while free RAM is near the margin (`4x`: the faster escalation) |
| `QE_MEMP_ESCALATE_S` / `QE_MEMP_RECOVER_S` | `3` / `30` | under pressure, the next action (or stage) after this many seconds (1 s when severe); back one stage per this many seconds of calm (doubled, up to 8x, when pressure returns soon after a step back) |
| `QE_MEMP_STEP_GB` / `QE_MEMP_RECOVER_GB` | `4` / max(4, margin / 2) | archive or pinned-prompt memory given back per action; how far above `QE_MEM_MARGIN_GB` free RAM must be to count as calm |
| `FLASH_ARCHIVE_HEADROOM_GB` | the whole archive budget | Flash-Next: how far ahead of use the archive's memory is pinned. By default the whole budget is pinned in the background right after the load, when that is fast; `n`: only `n` GB ahead of what is used |
| `QE_HOST_RESERVE_GB` | max(8, 8 % of RAM) | at start only, host-RAM plan (27B, Flash-Next, Mistral 5 Nano): RAM left to the system and the desktop when the n-gram table, the archive and the pinned prompts are sized ([Host memory](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/hardware.md#host-memory-flash-next)) |
| `QE_RAM_WAIT_S` | `20` | Flash-Next and Qwen4-35B-A3B, at start: seconds the host-RAM plan waits for free RAM (`MemAvailable`) when it is short of the full plan, as long as it rises or while the previous QEngine server on these cards is still exiting with 1 GB or more on them; `0` plans at once ([Host memory](https://github.com/bpx03/QEngine/blob/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab/docs/hardware.md#host-memory-flash-next)) |
| `QE_HOST_BASE_GB` | `6` | host-RAM plan: RAM counted for the server process (Python, vision encoder, CUDA) |
| `QE_LOAD_DROP` | Flash-Next `1`, 27B auto | during the load, a layer's model-file pages leave the page cache once every card has read that layer, so the files do not fill RAM next to the memory being pinned (in a memory-limited container this took the kernel's direct reclaim to its limit). Flash-Next: on (its n-gram table keeps its pages; `FLASH_WEIGHTS_COLD=0` turns it off too). 27B auto: on only when free RAM is short of the files plus the default archive and pinned prompts; otherwise the files stay cached for a quick restart. `0` = off, `1` = on |

<a id="host-ram-safety"></a>**Host RAM safety.** The archives (`QE_KV_ARCHIVE_GB`, `FLASH_KV_ARCHIVE_GB`) never take the machine below
`MemAvailable` minus `QE_MEM_MARGIN_GB`: pinning stops there and the archive's budget shrinks, with a log line
(`archive: host memory low, budget capped at …`). When another process takes memory later, the archive gives it back
(free pinned memory first, then conversations in eviction order, one at a time until the host is above the margin)
instead of the kernel's OOM killer ending the server. Free RAM alone reacts late (by the time it is below the margin the host may
already swap), so near the margin the engine also watches the kernel's memory-pressure stall times and the swap-in rate
(`QE_MEMP`, on by default). Under pressure it acts in stages, each with a log line: it stops growing (no pinning, the
archive capped at its size), returns the archive's free pinned memory, shrinks the archive a few GB at a time (least
recently used conversations first), drops pinned system prompts, and as the last step on Flash-Next unpins the n-gram
table, whose rows then come from the page cache (the same bytes, so replies don't change; decode is a few percent slower
until the next start). Every unpin runs between GPU steps. When the host has stayed calm for 30 s it steps back one
stage at a time, and growth resumes at the end; `/api/stats` shows the stage under `host_memory.pressure`. Pinning at start that finds no host memory (for example right after a crash) is retried for up to a
minute, and the log names the processes holding the most memory. On Flash-Next, pinned system prompts go only after
every conversation copy. When the Flash-Next archive is full, whole conversations go in the same order (least recently
used first, every conversation alike); nothing is trimmed, a conversation stays complete or goes.

**Known limitation (Flash-Next): under host RAM pressure the archive can lose more than it gives back.** Pinned archive
memory is held in 1 GB slabs, conversations share slabs, and a slab goes back to the system only when it is completely
empty. So when another program takes host RAM and the archive must give back 1 GB, it may have to drop several
conversations first; in simulation, 1.9 to 11.9 GB of conversations for 1 GB returned. The engine keeps serving, each
dropped conversation is logged and is recomputed when it returns, and output stays correct. A full archive with RAM to
spare doesn't do this, since new writes reuse the free room inside slabs. To avoid it, set `FLASH_KV_ARCHIVE_GB` so the
archive stays below what your machine can spare with your other programs running (RAM minus their use minus
`QE_MEM_MARGIN_GB`).

### Mistral 5 Nano

As of 2.7.3. `./qenano up` chooses `M5_LANE_STEP`, `M5_LANE_WORKERS`, `M5_LANE_SHARE` and `M5_SWAP_VALUE` for your machine ([how](#how-the-launcher-chooses)).

| setting | default | what it does |
|---|---|---|
| `M5_GDP` | `int8` | `int8`: fast mode (the recurrent layers' projections in INT8, one scale per 128 inputs, computed at load; 8-bit activations in some prefill steps); `bf16`: original mode, the projections as published. Any other value stops the start |
| `M5_KV` | `split`; on one and two cards `ram` | `split`: each card holds the K/V rows of its share of the positions (a third on three cards, all of them on one); `copy`: every card holds all of them (three or four cards; shorter contexts, 2.5-2.9 % faster with 8 or 32 conversations); `ram`: K/V rows in host RAM, index rows and a row cache on the cards ([model page](models/mistral-5-nano.md#context-and-memory)) |
| `M5_KV_RAM_TOKENS` | what VRAM and host RAM allow | `M5_KV=ram`: the pool of all conversations together, as positions (`4000000`, `500K`, `4M`) or as GiB of host RAM (`20G`); a million positions take 4.75 GB in the default format. On one card the room it needs on the card is taken before the experts get the rest, so a larger pool leaves fewer experts there (since 2.7.3; before, it could only make the pool smaller). A value that does not parse stops the start |
| `M5_KV_BITS` | `8` | format of the K/V rows: `8` = FP8 as published, `4`, `16` ([what they cost](https://github.com/bpx03/QEngine/blob/v2.7.3/docs/kv-cache.md#format)). The keys of the index stay FP8 in every format. Since 2.7.3; `--kv-bits` sets it |
| `M5_MTP` | `5` | the most drafts of a step, 0 to 5. `0`: no drafts of any kind, also none copied from the text, and the MTP layer is not loaded. The server sets it from `--mtp-k`; `--drafts off` is the same as `0`. Since 2.7.3 |
| `M5_KV_CACHE_ROWS` | `32768` | `M5_KV=ram`: K/V rows per layer that each card keeps in its cache (at least 256); fewer leave more VRAM for the pool and read more rows from host RAM |
| `M5_KV_SPLIT` | `auto` | `M5_KV=ram` on 3 cards, Linux: how the index rows are divided. `auto`: equal thirds, or shares by the free VRAM of the cards when thirds would hold much less than `M5_KV_RAM_TOKENS` asks for (or less than two whole contexts); `equal`: always thirds; `4,1,4`: these shares for cards 0, 1, 2. Unequal shares make room for more long conversations beside a busy desktop and decode 12-16 % slower (measured on 2.6.1) |
| `M5_COLD` | two cards: what VRAM needs; three: `0` | routed experts per layer kept in host RAM, the least used first; the cards read them over PCIe. Unset on two cards: as many as needed to keep `M5_COLD_KEEP_GB` free. Set on two cards, the context is worked out from what stays on the cards (since 2.7.2; before, cards with less than about 21 GiB free got 4,096 tokens). Unset on three cards: `0`, but when another program holds so much VRAM that not even a 4,096-token context fits, the server starts with the two-card rule instead (a WARNING line says so; decode speed in this fallback is not measured). No effect on one card, where the start fills the card with as many experts as fit |
| `M5_COLD_KEEP_GB` | two cards: about `2`; `4` with `M5_KV` or `M5_COLD` set | two cards (and three cards in that fallback, `4`): GiB each card keeps free after loading the experts, for the K/V pool and buffers. Unset, two cards keep what the context, a pool for 32 conversations and with `--vision 1` the largest image need. If you set it, the K/V rows stay on the cards unless `M5_KV=ram` is set too. More gives a longer context and puts more experts in host RAM. On one card it is unset: the start works out what the context needs, and a value replaces that |
| `M5_COLD_FOLLOW` | `1` | two cards with experts in host RAM: while a reply is written, the experts from host RAM that were used last stay in VRAM, in memory that only prompts need otherwise. `0`: they are read from host RAM every time. The text is the same. Gain, measured on a development build with two RTX 3090 behind a prompt of 8,193 tokens: one conversation with drafts 256 -> 294 tok/s, four conversations 568 -> 643 |
| `M5_PROMOTE` | two cards: `1` | two cards with experts in host RAM: `1` lets experts in host RAM that are used often change places with experts on the cards that are hardly used, between two steps of a reply. `0`: every expert stays where the start put it. The text is the same. Gain with two RTX 3090 on top of the K/V cache in host RAM: 0 to 7 % with one conversation, 7 to 14 % with 4 to 16; long prompts are read 2 to 3 % slower with it. No effect on one, three and four cards |
| `M5_OWN_FFN` | what the pool can spare | fast mode: each card keeps the whole matrices of some layers instead of its share, so less has to travel between the cards while a prompt is read. On three cards all of them take about 0.8 GiB more on each. Unset, the start takes as much of this as the K/V pool can spare without a shorter context, and the log says what it chose; on two cards, where the start puts experts into host RAM, it stays off, and on one card there is nothing to share. `0`: never; `1`: without the four dense layers (about 0.6 GiB); `2`: all; `3`: only the output projections of the recurrent layers (about 0.1 GiB). The sums are rounded in another place, so a greedy reply can differ between two values. Gain, measured on a development build with three RTX 3090: pieces of a prompt of 604 to 8,014 tokens are read 7 to 18 % faster with GPU P2P, 15 to 22 % without |
| `M5_SLOTS` | `32` | conversations served at once (1-32, at most `M5_ROWS`; on one card 16 fit with the default context); more wait in the queue. A free slot costs no memory (`QE_MAX_SEQS` sets it too) |
| `M5_ROWS` | `32` | rows a decode step can have: `8`, `16` or `32`. Fewer need less VRAM (`8` instead of `32`: about 0.35 GB and 200 bytes per token of context on each card), and no more conversations than that run at once. On four small cards the start chooses it, like `M5_KV`, `M5_KV_CACHE_ROWS` and `M5_COLD`, unless you set it |
| `M5_VISION_ROOM` | set by the server | Four cards only: what the largest image needs on the card of the image encoder, with room for what the start and the first image take, `card:bytes`. With `--vision 1` the server fills it in, and a card under 20 GB keeps that much free. Nothing to set by hand; `--max-image-pixels` makes it smaller. |
| `M5_WARM` | `1` | a conversation keeps its place in the K/V pool between two messages, so the next one goes on at once; the least recently used one gives it up when another conversation needs the room. `0`: it leaves the pool after every reply and is copied back from the archive for the next message, as up to 2.6.1. The text is the same |
| `QE_RESERVE_GB` | `0.75` GiB per card, `1.25` on a card that drives a display | GB each card keeps free beside the K/V pool; one value or one per card, e.g. `0.8,2,0.8` |
| `M5_LOOKUP` | `1` | lookup drafts beside the MTP drafts: where the reply repeats text from earlier in the conversation (file edits, quoted code), the words that followed there are proposed as drafts; `0`: off |
| `M5_PLAN` | `1` | several conversations at once: the engine chooses the rows and drafts of each step by the speed of the last whole rounds, with step times it learns while it runs. `0`: the rule of 2.6.2. The text is the same, and a conversation that runs alone is not affected. Gain, measured on a development build with three RTX 3090, agents at work: six at once 1,411 -> 1,466 tok/s, four 1,203 -> 1,245; on recorded sessions about 1 %, which is near the noise |
| `M5_START_LINGER_US` | `300` | a request that starts beside running replies: how long, in microseconds, the engine waits for the next call of that start before it computes another round of the other replies. The new request gets its first token sooner. 0 to 5000, `0` = off; anything but a number stops the start. Gain, measured on a development build with three RTX 3090: first token of 24 short messages beside two running replies, median 80 -> 53 ms |
| `M5_PAUSE_MS` | `350` on three cards | while a reply is being written, one chunk of another prompt takes at most about this many milliseconds, so the reply does not stand still for longer. A long prompt beside a reply gets its first token slightly later. `0`: no limit, as in 2.6.2, and the default on one, two and four cards. On one card a limit makes each pause shorter, but there are more of them and the prompt takes much longer. Gain, measured on a development build with three RTX 3090: longest pause of a reply beside a prompt of 199,039 tokens 406 -> 382 ms, first token of the prompt 18.3 -> 18.7 s; beside 598,929 tokens 628 -> 383 ms against the build before the limit, 65.1 -> 66.2 s |
| `M5_ARCHIVE_MIN_TOKENS` | `0` | a conversation with fewer tokens than this behind its shared system prompt is not kept when its reply is done, and its next turn starts from the system prompt; `0`: every one is kept. With many short requests beside a few long conversations e.g. `4096`, so the short ones do not push the long ones out of the archive |
| `M5_LANE_WORKERS` | half of the processor's threads, at most `16` | One card: how many threads compute experts, for prompts and while a reply is written. The rest is for the threads that write the reply and drive the card; more is often slower. At most all but 4; `0`: no threads of its own. The log shows the number (`the processor lane: ... workers`) |
| `M5_LANE` | `1` where the processor can do it | One card: `0` = the processor computes no experts at all, the card reads them from host RAM |
| `M5_LANE_STEP` | `1` from 16 threads with AVX-512 or 20 with AVX2, else `0` | One card: the processor computes experts while a reply is written too. `0`: only for prompts; try it when other programs keep the processor busy |
| `M5_LINKS` | `1` | where the start has chosen GPU P2P, it also times how fast a prompt's data moves between the cards by P2P and through host RAM, and prompts go through host RAM where that is clearly faster. The result is kept in the start-up cache (`QE_COMM_CACHE=refresh` measures again), and a line `steps exchange ..., prompts ...` shows the choice. `0`: not timed, as in 2.6.2; the same when `QE_COMM` names a path or `QE_COMM_PROBE=0` |
| `QE_KV_ARCHIVE_GB` | set by the host's RAM, at least `128` where that fits ([archive size](#archive-default)) | host RAM for idle conversations, in GiB; kept below `MemAvailable` minus a margin while it fills; `0` = off (nothing is reused) |
| `QE_READ_AHEAD` | `1` | after a start, and only while nobody asks for anything, the server reads the system prompt and tools of the last three conversations again, so a new session that begins with the same ones gets its first token sooner. For that it keeps them on disk as token ids, from 4,096 tokens on, in `~/.cache/qengine/heads` (Docker: the `qengine-cache` volume), readable only by your user; the messages are never kept there. `0`: nothing is kept and nothing is read, which is what you want for benchmarks. Files from before stay until you delete them. Gain, measured on a development build with three RTX 3090: first token of a first prompt of 21,400 tokens, 19,520 of them known, 1.12 -> 0.15 s |
| `QE_SIDE_EFFORT` | `low` | reasoning effort (`low`, `high` or `max`; `0` = off) for Claude Code's requests on `/v1/messages` that sum up a web page or name a session. Nobody sees their reasoning. The server knows them by their form: a single message, no tools, and Claude Code's own session in `metadata.user_id`. Other clients are not affected. A request that names its reasoning itself (`thinking`, `reasoning`, `reasoning_effort`, `enable_thinking`, `thinking_budget`, `max_thinking_tokens`, `thinking_token_budget`, `custom_params` or `chat_template_kwargs`) keeps its own; `output_config.effort` alone does not count, because Claude Code sends the session's effort there. `0`: they run at the effort of the request or the server, as in 2.6.2 |
| `QE_VISION_WAIT_S` | `600` | `--vision 1`: how long an image request waits for free pool pages for its encode before HTTP 503 |
| `QE_VISION_DTYPE` | `fp16` | `--vision 1`: precision of the image encoder's matrix products. `bf16`: as up to 2.6.2, less accurate at the same speed; `fp32`: the reference, about 4.5 times slower (the tested answers had the same facts) |
| `QE_VISION_CARDS` | all | `--vision 1`: `1` computes every image on one card. By default larger images, and several at once, use more of them |
| `QE_VISION_KEEP_S` | `300` | `--vision 1`: seconds that parts of the encoder's weights may stay in free VRAM after an image; `0`: they leave at once |
| `QE_EXIT_HOOK_S` | `5` | seconds the open requests get to receive their error before the process exits after a device fault (exit code 75, for a restart) |

One library runs on [one](models/mistral-5-nano.md#one-card), [two](models/mistral-5-nano.md#two-cards), three or [four](models/mistral-5-nano.md#four-cards) cards; the start takes the number from the list of cards
(one card on Windows: [by hand](models/mistral-5-nano.md#one-card-on-windows)). On one card `M5_COLD`, `M5_COLD_FOLLOW`, `M5_PROMOTE` and
`M5_KV_SPLIT` do nothing, and the log says so. The other `M5_*` names are for tests and measurements. When a pair of cards has
no peer access (P2P), all exchanges go through pinned host memory, which is slower; the `[comm]` lines at start show the path.
`QE_P2P=0`, `QE_COMM` and `QE_DECODE_COMM` work as on the 27B, except that `QE_DECODE_COMM=auto` follows the link probe and
times no decode steps, and `QE_COMM=p2p` copies with the copy engines, as `ce` does. A context that does not fit the free VRAM (or, with `M5_KV=ram`, the host RAM) is
lowered at start with a `WARNING context reduced` line.

### How the launcher chooses

`./qenano up` takes the first of these that exists: what you set by hand (`tools/portable.py override`), the winner of `./qenano calibrate`, the measurement of this machine, safe settings.

**The measurement** (`tools/lane_probe.cpp`) runs once, at the first start on a machine, and again after a change of its processors, memory, card or engine. It computes made-up experts in RAM with the
engine's own code, for several numbers of threads, while the card copies experts over the PCIe link, for both use the same RAM: a desktop with two memory channels can lose a good part of one to the
other, a server with eight does not. The processor then gets the share of the missing experts that is its share of what both do together (`M5_LANE_SHARE`), with the fewest threads that do as well as
more (`M5_LANE_WORKERS`). If both together are not 10 % faster than the link alone, the processor computes none while a reply is written (`M5_LANE_STEP=0`).

**Two cards:** `./qenano up --cards 2` (or `--cards 0,2`, as `nvidia-smi` numbers them) uses the engine's own settings for several cards; nothing is measured, since the split is for one card only. LoRA finetunes and the steering fields `when`, `level` and `avoid` need one card and are refused with the reason.

`./qenano measure` measures again, for example when something else was running the first time. `./qenano up --no-measure` starts without. If the measurement is not possible (no `g++`, for example), the
start goes on with safe settings. `.venv/bin/python tools/portable.py plan` shows what was found and why.

## Activation steering

Qwen3.8-27B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Inkling-2-Mini, Mistral 5 Nano and Muse Glimmer 1.5 can steer the model with control vectors: a direction per
layer (or one direction for all layers) that is added to the residual stream at a layer's output (`add`), or whose
component is removed from it (`project`). A vector changes one documented trait of
the replies (for example the answer language or the tone) without changing the prompt.

### Loading vectors

Vectors are loaded when the server starts; a vector that fails a check is not loaded (see below), and one asked for explicitly stops the start with the reason. Without these
variables nothing is loaded and the engine runs exactly as without the feature.

| variable | meaning |
|---|---|
| `QE_STEER=<file.gguf>[:scale]` | one vector file (its sidecar: `<file>.json`, or `QE_STEER_META=<path>`); the optional scale replaces the sidecar's default. A single `QE_STEER` vector is also the default vector |
| `QE_STEER_DIR=<dir>` | every `*.gguf` in the directory, each with its sidecar; names must be unique. The `QE_STEER` file may lie there too: it is loaded once |
| `QE_STEER_DEFAULT=<name>` | the vector applied to requests without a `steering` field (default: the single `QE_STEER` vector when it is the only one loaded, else none; `off` = none) |

The log shows one line per vector (`steering: <file>, mode=…, layers lo..hi …`).

`build/flash_run` (Flash-Next, `flash_run_q35` for Qwen4-35B-A3B) loads vectors with the same variables, but it has no
requests, so these pick the run's selection (the server ignores them; use the request's `steering` field there):

| variable | default | meaning |
|---|---|---|
| `QE_STEER_VEC=<name>` | the default vector (the only one, when one is loaded) | the vector of the run |
| `QE_STEER_OFF` | `0` | `1`: no vector |
| `QE_STEER_MODE` | the vector's | `add` or `project` |
| `QE_STEER_LAYERS=lo:hi` | the mode's range | the layer range |
| `QE_STEER_SCALE` | `1` | multiplies the mode's default scale |

### Vector format

- **`<name>.gguf`**: a llama.cpp control-vector file: GGUF version 3, `general.architecture = "controlvector"`,
  `controlvector.layer_count`, and one F32 tensor `direction.<L>` of shape `[hidden_size]` per layer `L` (a contiguous
  range; 27B: hidden size 5120, layers 0..63; Flash-Next: 2560, layers 0..47; DeepSeek-V4.1-Flash: 5120, layers
  0..39; GLM-5.3-Flash: 4096, layers 0..44; Inkling-2-Mini: 2304, layers 0..47 = the 48 layer visits, see below). `direction.L` acts at layer `L`. With the sidecar's `"dir": "shared"` the file holds exactly one tensor
  (`controlvector.layer_count` 1, any index) and that one direction applies at every layer (a directional-ablation
  vector fitted at one layer); layer ranges then cover all layers of the model.
- **`<name>.json`** (the sidecar), required: `direction` (how the vector was measured), `effects.intended` (the
  behaviour change it is meant to cause), `mode` (`"add"` or `"project"`, the default mode). Optional: `name`,
  `description`, `scale` (default 1), `layer_range` `[lo, hi]`, `per_layer_strength` `{"L": alpha}`, `modes`
  (`{"<other mode>": {"layer_range", "scale", "per_layer_strength"}}`), `hidden_size`, `compatibility.model`
  (one checkpoint or a list: matched against the checkpoint's `qengine_checkpoint` in its `config.json`, e.g.
  `bpx03/Qwen3.8-Flash-Next-QEngine@1.3.4.1`; checkpoints without that field are matched by directory name),
  `vector_file_sha256` (checked when present), `dir` (`"per-layer"`, the default, or `"shared"`). For a GGUF model
  directory without `config.json` (DeepSeek-V4.1-Flash) `compatibility.model` is matched against the directory name
  (e.g. `UD-IQ2_XXS`).

Per row and per layer `L` in the selected range, with `h` the residual after layer `L`:

- `add`: `h ← h + scale · alpha_L · v_L`;
- `project`: `h ← h − scale · alpha_L · (h · v̂_L) v̂_L` with `v̂_L` the unit direction (`scale` 1 removes the
  component completely).

DeepSeek-V4.1-Flash keeps 4 hyper-connection streams per token instead of one residual. There `project` removes the
direction from every write into them: the attention output and the MoE output (shared and routed experts, including the
CPU-computed ones) of every steered layer become `y − scale · alpha_L · (y · v̂_L) v̂_L` before they enter the streams,
on every path (decode, draft verification, prompt chunks, all cards). `add` adds `scale · alpha_L · v_L` to each of the
4 streams at the layer's output. The DSpark draft head is not steered.

GLM-5.3-Flash has 4 such streams too and is steered the same way: `project` removes the direction from every
attention, dense MLP and MoE output (shared and routed experts, including the rows the CPU lane computes) of every
steered layer before it enters the streams, on every path (decode, draft verification, prompt windows and parts, all
cards; with `GLM_SEQS=2` each sequence's rows by their own request). `add` adds `scale · alpha_L · v_L` to the layer's
MLP / MoE output. The MTP draft head is not steered. `GLM_LANE_DEFER` (opt-in) would add the CPU lane's rows past the
projection: while vectors are loaded it is turned off (one warning).

Inkling-2-Mini runs its 24 layers as 48 layer visits (layers 6-17 three times), and its steering layers are those
visits: 0-5 = layers 0-5, 6-17 / 18-29 / 30-41 = layers 6-17 in passes 1 / 2 / 3, 42-47 = layers 18-23. `project`
removes the direction from both writes of every steered visit (the attention output and the MoE output, each after its
short convolution, before the residual and the block states take it), on every path (decode, draft verification,
batched rows of several conversations, each by its own request, prompt chunks, one or two cards). `add` adds
`scale · alpha_L · v_L` to the visit's MoE output. The embedding is not projected, the DSpark draft head is not steered.

The engine refuses a file with another architecture or GGUF version, a wrong shape or dtype, non-finite values,
missing or repeated layers, a missing sidecar or one without `direction` / `effects.intended`, an unknown mode, a
negative project strength, a sha256 mismatch, a name already loaded, or a vector measured on another checkpoint
(`QE_STEER_MODEL_CHECK=0` skips that check). A refused vector is not loaded, and the server starts without it: one
`[steering] WARN` line in the log says which file and why, and `GET /v1/steering` and `/api/stats` (`steering`) list it
under `dropped`. A vector asked for explicitly (`QE_STEER_DEFAULT`, Docker `QE_STEERING=<name>` or `1`, a lone
`QE_STEER` file) that cannot be loaded stops the start with one message instead; a request naming a dropped vector
gets a 400 with the reason. Own vectors: add the checkpoint's `qengine_checkpoint` to `compatibility.model`.

### Per-request selection

Every OpenAI and Anthropic request may carry a `steering` field; at most one vector is active per request:

```json
"steering": "french"
"steering": {"vector": "french", "scale": 0.5}
"steering": {"vector": "french", "mode": "project"}
"steering": {"vector": "french", "mode": "add", "scale": 0.5, "layers": [2, 8]}
"steering": false
```

- Without the field (or `true`) the server default applies; `false` turns steering off. `"ablate": true` / `false` is
  accepted as an alias of `"steering": true` / `false` (`steering` wins when both are given).
- `scale` multiplies the chosen mode's default scale. `mode` overrides the default mode; without `layers` the chosen
  mode's default range applies. `layers` (`[lo, hi]`, inclusive) must lie within the file's layers.
- An unknown vector (the reply lists the loaded ones), a bad mode, a bad layer range or an unknown field gets HTTP 400.
- `GET /v1/steering` lists the loaded vectors with their defaults, file layers and per-mode defaults.

Requests with different steering are batched together; a request without steering gives the same tokens as on a
server without vectors. The draft head (MTP / DSpark) is not steered (drafts are verified by the steered model). Not available in
Flash-Next's `pp` mode. Cached prompts, kept conversations and shared system-prompt starts are keyed by the steering
selection: a request never reuses a state computed with other steering (DeepSeek-V4.1-Flash: the held conversation, its
prompt-end restore point, the host-RAM archive and the shared prefixes alike; GLM-5.3-Flash: the live conversation,
every prefix / prompt-end / answer-end snapshot, the parked replies of time slicing and the archive behind them;
Inkling-2-Mini: the slots, the prefix store and the parked replies).

### Steering that changes inside a reply (Mistral 5 Nano)

The prompt and the thinking are read without steering; the engine turns the vector on inside the reply, at an exact token:

```json
"steering": {"vector": "french", "scale": 5, "after": 25, "snap": true, "until": 12, "hold": 0.6}
"steering": {"vector": "french", "level": 2, "after": 25, "snap": true, "live": true}
```

| field | effect |
|---|---|
| `start` | `"answer"` (default): counted from the first token behind the thinking; `"reply"`: from the first token of all |
| `after` | tokens that stay as they are |
| `snap` | wait for the end of the sentence behind `after` |
| `ramp` | reach the full strength over so many tokens |
| `until`, `hold` | behind `until` tokens go down to the share `hold` of the strength (0: off) |
| `level` | a floor instead of a constant push: 0 is ordinary text, 1 the concept's natural level; a token that is there already gets nothing. Needs `NAME.floor.json` beside the vector (`steerlab/tools/calibrate.py` of [nano-steerlab](https://github.com/leviaai/nano-steerlab)); `scale` is then the most it may add (default 10). One card only |
| `when` | **automatic steering**: off until a detector fires, checked at every token. The name of a detector vector, or `{"vector": NAME, "above": 0.5}` (0: ordinary text, 1: the concept; without `above` the threshold in its `NAME.floor.json`). The detector sits at the vector's block or an earlier one. One card only |
| `limit` | with `when`: let go for the rest of the reply behind so many pushed tokens (default 6; 0: never). A model that was asked for the concept insists on it, and pushing on makes it correct itself in circles |
| `rewind` | with `when`: an answer in whose first sentence the detector fires is begun again, before anything of it was sent. `{"write": "In English:\n\n"}`: with these words, and `"push"` pushed tokens behind them (default 0); `true`: with 3 pushed tokens and no words. `{"rule": "Style rule for your answer: it ..."}`: any objective in plain words, for the whole answer. See below |
| `avoid` | `true`: a ceiling instead of a push: takes the concept out as far as it is above `level` (default 0). Gentle; for French it was too weak, use a negative `scale` with `when` |
| `live` | multiply by the knob of `POST /v1/steering/live` `{"scale": 0.5}`, also in replies that are running |

**Automatic steering** pushes only while the model itself is turning to something, and lets go by itself:

```json
"steering": {"vector": "fr_b29_what", "when": "fr_b26_when", "scale": -4}
```

At every token the engine reads the detector at block 26. Below the threshold nothing at all is added, so the reply is the same text as without steering; above it, block 29 is pushed in the same step. `steerlab.py gate` of [nano-steerlab](https://github.com/leviaai/nano-steerlab) makes such a pair for a topic, a language or anything you have texts of.

**A rule that appears only when it is needed**, for anything you can say in words:

```json
"steering": {"vector": "nolists_b29_what", "when": "nolists_b22_when", "scale": -4,
             "rewind": {"rule": "Style rule for your answer: it is written in connected paragraphs. It is not an answer that uses bullet points."}}
```

The model answers as always until the detector fires. That sentence is dropped before it is sent, the rule is added to the end of the user's message, and the model goes on from the sentences that stay. With `"drop_thinking": true` a second new start goes without the thinking, where the model may have settled on what the rule forbids ("recommend the Kindle"). Behind two new starts the gate only pushes. A reply in which the detector never fires is the same text as without steering, and the rule costs no tokens there. The answer comes sentence by sentence instead of token by token. The rule loses against a user who asks for the opposite; behind a tool's result it goes to the end of the thinking, where it is weak. `steerlab.py gate NAME --avoid '...' --instead '...'` makes the detector and finds the setting; numbers in its README.

**Beginning the answer again with given words**, for a language without exceptions:

```json
"steering": {"vector": "fr_b29_what", "when": "fr_b26_when", "scale": -4, "rewind": {"write": "In English:\n\n", "push": 2}}
```

A gate alone often leaves the first word standing ("Un volcano enters eruption"). Here the server holds the first sentence of the answer back until the detector has read it; if it fired, the sentence is dropped and the answer begins again with the given words, at most twice. Of 24 answers to French questions 24 came in English, 20 in clean sentences (the gate alone: 20 and 7; no steering: 0 and 23). Choose the words with care: "In short," made the model talk about its own draft where a word count was asked for. Behind the first sentence the reply streams as always and the gate only pushes. `usage.steered.rewinds` counts the new beginnings. Requests with stop strings, structured output, logprobs or a forced tool call keep the plain gate. Do not use it where French may be asked for: a translation then goes wrong more often than with the gate alone.

A detector's `NAME.floor.json` can hold `gate_first`, a threshold for the first token of the answer alone (`steerlab.py gate --first`).

**A default for programs that cannot send the field** (coding agents, chat programs): `POST /v1/steering/default` with `{"steering": {...}}` counts at once for every later request without a `steering` of its own; `{"steering": false}` ends it. It is forgotten when the server stops; `nanocode steer` remembers it. `GET /v1/steering/state` says what is set and whether a reply is being pushed at this moment, `/v1/models` shows the setting under `steering`, and a reply's `usage.steered` counts its pushed tokens and says if it let go.

Drafts are cut at the point where the steering begins, so the first steered token is the one asked for. A conversation whose steering changed is not kept in the prompt cache: its rows were computed with
different vectors. Its prompt is read again on the next turn; shared system prompts are still reused.

[nano-steerlab](https://github.com/leviaai/nano-steerlab) has ready ones and makes new ones: from a direction that somebody found to its layer, its SAE features and a tested setting.

### Notes

- **KV reuse is per steering setting**: cached prefixes, checkpoints, the archive and shared prefixes are kept per
  (vector, mode, layers, scale). Changing the steering in the middle of a conversation recomputes the prompt once.
- **A vector belongs to one checkpoint**: the engine checks the hidden size, the layer range and, when the sidecar
  names it, the checkpoint. Keep one vector directory per model.
- Large `add` scales (or many layers at once) degrade the text; `project` is safe over wide ranges with scale ≤ 1.

