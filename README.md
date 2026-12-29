# QENano Turbo 3090

**Mistral 5 Nano (95B) on a single RTX 3090: 131 tokens/s for one conversation, 241 for sixteen.**

A fork of **[QEngine](https://github.com/bpx03/QEngine)** by Krzysztof Jagus, cut down to one model on one card, tuned for it, and extended with LoRA finetunes and steering you can turn while the model writes.

| 500-token replies, tokens/s | 1 conversation | 16 conversations |
|---|---|---|
| QEngine 2.7.1, unmodified | 63 | 76 |
| **QENano Turbo 3090** | **131** | **241** |
| | **2.1x** | **3.2x** |

<sub>Same machine, same session: RTX 3090 (270 W), 2 x EPYC 7742, 2 memory nodes, PCIe 4.0 x16, 2026-12-27. Your processor, RAM and PCIe link matter as much as the card: a desktop with one memory node has not been measured, and there the original may be closer. A fresh install of this repository on a second machine (2 x EPYC 7642, shared with other users, 2026-12-29) gave 128 to 142 and 250 to 265 in three runs.</sub>

## What this fork adds

**Speed on one 24 GB card**
- **The processor and the card share the missing experts.** The model does not fit into 24 GB, so most experts lie in RAM. For those that are not on the card, the processor computes 11 of 16 parts itself and the PCIe link carries the rest at the same time (`M5_LANE_SHARE`).
- **Smarter choice of what stays on the card:** by how often an expert was used lately, not only by when (`M5_SWAP_VALUE`).
- **Experts spread over the memory nodes** next to the card, for servers with several (`M5_HOME_ANY`, `M5_HOME_NODES`).
- **A launcher that reads your machine** (threads, quotas, memory nodes, PCIe) and picks these settings; `./qenano calibrate` measures alternatives.
- **The answers do not change:** in the tests on 2.7.1 the scores behind every token (logits) were bit-identical to the original's.

**LoRA finetunes**
- Merged into the weights at start: PEFT, NeMo or `nano-lora-v1`, folder or zip. An adapter for another base model, or with parts that do not fit, is refused with the reason.

**Steering you can turn while it writes**
- Start a steering vector at an exact token, wait for the end of a sentence, ramp, hold, let go, or change it live. [How to use it](docs/advanced.md#steering-that-changes-inside-a-reply-mistral-5-nano).
- Example: a French dial. 48 of 48 answers switched to French at the chosen point and 44 of 48 stayed factually right (46 without steering). The French is not clean yet: 19 of 48 passed a strict language check.
- Requests without steering are not touched: 14 of 14 test replies were identical to those of the engine without this feature.

**SAE toolkit** ([`addons/steerlab`](addons/steerlab/README.md))
- Records the model's activations at 7,000 to 11,000 tokens/s and trains sparse autoencoders (SAEs) on the same card: about 7 minutes and $0.05 for a small one.
- Goes from a vector or an idea ("cats") to a tested steering feature with one command.

## Install

**You need**

| | |
|---|---|
| Card | RTX 3090 24 GB. Other 24 GB cards may work and are untested |
| System | Linux, NVIDIA driver and [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) 13.1 or later |
| RAM | 96 GB or more recommended. The original also ran with 58 GiB available, about a third slower |
| Processor | AVX2; 32 or more threads for the speeds above |
| Disk | 75 GB |
| Software | Python 3.12, g++, git, curl |

On Ubuntu 24.04, with the driver and the CUDA toolkit installed:

```bash
sudo apt install -y build-essential git curl python3.12-venv
```

**Install and start**

```bash
git clone https://github.com/leviaai/QENano-Turbo-3090.git
cd QENano-Turbo-3090
./qenano setup        # checks the machine, builds the engine (about 10 min), downloads the model (63 GB) and checks it
./qenano up           # starts the server, about a minute
./qenano test         # asks one question
./qenano speed        # tokens/s on your machine
```

`./qenano setup --check` only looks at your machine. If setup is interrupted, run it again: it goes on where it stopped. The model can lie on another disk: `MODEL_DIR=/big/disk/Mistral-5-Nano ./qenano setup`.

**Every day**

```bash
./qenano up --mode batch                 # settings for many conversations at once
./qenano up --adapter my-finetune.zip    # with a LoRA finetune
./qenano up --vectors my-vectors/        # with steering vectors (.gguf), used only by requests that ask for them
./qenano status                          # also: stop, log, calibrate
```

## Use it

The server speaks the OpenAI and Anthropic APIs on `http://127.0.0.1:18081/v1`; the model is called `qenano`.

```bash
curl http://127.0.0.1:18081/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about graphics cards."}],
  "reasoning_effort": "low"
}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:18081/v1", api_key="none")
print(client.chat.completions.create(model="qenano", messages=[{"role": "user", "content": "Hello!"}]).choices[0].message.content)
```

With a vector loaded, a request turns it on from token 25, at the next end of a sentence:

```json
"steering": {"vector": "pair_b29", "scale": 5, "start": "answer", "after": 25, "snap": true}
```

**There is no API key.** The server listens on this computer only. From another one, use an SSH tunnel: `ssh -L 18081:127.0.0.1:18081 user@machine`.

## If something goes wrong

| | |
|---|---|
| setup says `MISSING` | the line says what to install |
| `the build failed` | `logs/build.txt`; most often the CUDA toolkit is older than 13.1 |
| the download stops | run `./qenano setup` again; details in `logs/download.txt` |
| the start fails | `./qenano log`. The launcher has already tried simpler settings by itself. Is another program using the card (`nvidia-smi`)? |
| slower than expected | the first reply after a start is always slower. Then `./qenano calibrate` |
| `404` for a model name | use `qenano`, or the name that `./qenano status` shows with a finetune |

## More

- [Model page](docs/models/mistral-5-nano.md), [API](docs/api.md), [clients such as Claude Code](docs/clients.md), [advanced settings](docs/advanced.md)
- `bash tests/run.sh`: the tests that need neither a card nor the model
- Seven SAEs with a catalogue of every feature: Hugging Face `Levia-AI/mistral-5-nano-saes`. Experiments and raw results: GitHub `leviaai/nano-steerlab`

## What was removed, and the original

This fork runs Mistral 5 Nano on one card and nothing else. The engines for other models, Windows, Docker images and converters are gone from here. For those, for two or more cards, or for support of the engine itself, go to the original: **[github.com/bpx03/QEngine](https://github.com/bpx03/QEngine)**. The full tree this fork started from is the tag `full-qengine-2.7.1-base`.

## Credits and licence

- **[QEngine](https://github.com/bpx03/QEngine)** is by Krzysztof Jagus and [its contributors](docs/contributors.md): the engine, the one-card mode, the server and the drafts are their work. If this is useful to you, [buy the author a coffee](https://buymeacoffee.com/bpx03).
- Fork and additions: [leviaai](https://github.com/leviaai), written with Claude Code. This is not an official QEngine release; please report problems of the fork here, not there.
- Code: [MIT](LICENSE). The model has its own licence, the Mistral 5 Ecosystem Open-Weight License: read it before wider use.
