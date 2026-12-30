# QENano Turbo 3090

**Mistral 5 Nano (95B) on a single RTX 3090: 131 tokens/s for one conversation, 241 for sixteen. On two: 357 and 671.**

**Made for rented GPUs.** This is mainly a cheap way to run Nano on a rented machine, such as one from [Vast.ai](https://vast.ai): a small card plus enough RAM for the rest of the model, instead of a big card that holds all of it. [What to rent](#what-to-rent).

A fork of **[QEngine](https://github.com/bpx03/QEngine)** (2.7.3) by Krzysztof Jagus, cut down to one model on one card (or [two](#two-cards)), tuned for it, and extended with LoRA finetunes and steering you can turn while the model writes.

| 500-token replies, tokens/s | 1 conversation | 16 conversations |
|---|---|---|
| QEngine 2.7.1, unmodified | 63 | 76 |
| **QENano Turbo 3090** | **131** | **241** |
| | **2.1x** | **3.2x** |

<sub>Same machine, same session: RTX 3090 (270 W), 2 x EPYC 7742, 2 memory nodes, PCIe 4.0 x16, 2026-12-27. Your processor, RAM and PCIe link matter as much as the card: see the second table. A desktop with two memory channels has not been measured. A fresh install of this repository on a second machine (2 x EPYC 7642, shared with other users, 2026-12-29) gave 128 to 142 and 250 to 265 in three runs.</sub>

**Other machines and two cards** (Threadripper PRO 3955WX, one memory node, 15 processors allowed, 25 GB/s PCIe, no GPU P2P; 2026-12-30)

| 500-token replies, tokens/s | 1 conversation | 16 conversations |
|---|---|---|
| one RTX 3090, as published before (2.7.1, processor not used) | 103 to 108 | 151 to 154 |
| one RTX 3090, now (2.7.3, split measured at the first start) | 119 to 121 | 187 to 190 |
| **two RTX 3090** (`--cards 2`) | **357 to 360** | **671 to 691** |

<sub>Two or three runs each. The speed of two cards is the engine's own, from QEngine 2.7.3; this fork only makes it a switch. Every split that was tried, and the raw numbers: [measurements](docs/measurements.md).</sub>

## What this fork adds

**Speed on one 24 GB card**
- **The processor and the card share the missing experts.** The model does not fit into 24 GB, so most experts lie in RAM. For those that are not on the card, the processor computes a part itself and the PCIe link carries the rest at the same time (`M5_LANE_SHARE`; 11 of 16 on our EPYC, on other machines what the first start measures).
- **Smarter choice of what stays on the card:** by how often an expert was used lately, not only by when (`M5_SWAP_VALUE`).
- **Experts spread over the memory nodes** next to the card, for servers with several (`M5_HOME_ANY`, `M5_HOME_NODES`).
- **A launcher that measures your machine.** The first start times the processor, the RAM and the PCIe link together, a few seconds with the engine's own code, and splits the missing experts after that ([how](docs/advanced.md#how-the-launcher-chooses)). `./qenano calibrate` tries alternatives with the model itself.
- **The answers do not change:** in the tests on 2.7.1 the scores behind every token (logits) were bit-identical to the original's.

**LoRA finetunes**
- Merged into the weights at start: PEFT, NeMo or `nano-lora-v1`, folder or zip. An adapter for another base model, or with parts that do not fit, is refused with the reason.

**Steering you can turn while it writes**
- Start a steering vector at an exact token, wait for the end of a sentence, ramp, hold, let go, or change it live. [How to use it](docs/advanced.md#steering-that-changes-inside-a-reply-mistral-5-nano).
- Example: a French dial. 48 of 48 answers switched to French at the chosen point and 44 of 48 stayed factually right (46 without steering). The French is not clean yet: 19 of 48 passed a strict language check.
- Requests without steering are not touched: 14 of 14 test replies were identical to those of the engine without this feature.

**Automatic steering**
- Off until the model itself turns to something, pushes it away, off again: checked at every token, inside the engine.
- Example: *avoid French*. None of 36 replies stayed French. With nothing to avoid, 300 of 300 maths and knowledge replies were the same text as without steering, and maths *after* a steered passage was as good as before (90 against 92 of 100, within chance). The same push left on all the time cost 8 of 100 maths answers.
- It lets go for the rest of a reply after 6 pushed tokens (`limit`). So "say it in French" gets a right answer instead of a model that argues with itself.
- One command makes such a pair for another language or topic. Limits and all numbers: [steerlab](addons/steerlab/README.md#automatic-steering-gate).

**A coding agent, ready to use** (`./nanocode`)
- [Mistral Vibe](https://github.com/mistralai/mistral-vibe) set up for this server, with web search and a menu for finetunes, steering and how often it asks. [How](#the-coding-agent).

**SAE toolkit** ([`addons/steerlab`](addons/steerlab/README.md))
- Records the model's activations at 7,000 to 11,000 tokens/s and trains sparse autoencoders (SAEs) on the same card: about 7 minutes and $0.05 for a small one.
- Goes from a vector or an idea ("cats") to a tested steering feature with one command.

## What to rent

Nano takes 63 GB. A card that holds all of it has 80 GB or more and costs several times as much per hour. This engine keeps the busiest parts on a 24 GB card and the rest in RAM, so look for **a small card with a good amount of RAM, many processor threads and a fast PCIe link**.

**Filters for Vast.ai**

| Filter | Minimum | Better | Why |
|---|---|---|---|
| GPU | 1 x RTX 3090, 24 GB | same | what this fork is tuned for |
| CPU RAM (your share) | 64 GB | 96 GB or more | the experts that are not on the card take about 48 GB of it. With less than about 60 GB free it gets slower or does not start |
| CPU threads (your share) | 16, AVX2 | 32 to 48, AMD EPYC | the processor computes about two thirds of what the card is missing |
| PCIe bandwidth | 12 GB/s | 20 GB/s or more (4.0 x16) | usually the main limit of the speed. Many cheap offers have 3 to 12 |
| Disk space | 100 GB | 150 GB | model 63 GB, engine, room to work. You choose it when renting and it cannot grow later |
| Disk speed | 1,000 MB/s | 2,000 MB/s or more | how fast the model loads at each start, not tokens/s |
| Internet download | 500 Mbit/s | 2,000 Mbit/s or more | 63 GB take about 17 minutes at 500 and 4 at 2,000, and you pay for that time |
| Max CUDA | 13.1 | same | the driver is the host's, you cannot update it |
| Reliability | 98 % | 99 % or more | |

<sub>The speeds above were measured on machines with 48 threads or more, 25 GB/s PCIe and far more than 96 GB of RAM. "Minimum" is what the engine's needs suggest: it should run, slower, and has not been measured.</sub>

The same as a search for the `vastai` command (`pip install vastai`):

```bash
vastai search offers 'gpu_name=RTX_3090 num_gpus=1 rentable=true cpu_ram>=96 cpu_cores_effective>=16 pcie_bw>=20 disk_bw>=1000 inet_down>=500 disk_space>=100 cuda_max_good>=13.1' --storage 100 -o dph_total
```

If it finds nothing, lower `cpu_ram` to 64 first, then `pcie_bw` to 12. Choose a template that has the CUDA toolkit 13.1 or later, and keep the disk at 100 GB or more.

**What it costs**

| On Vast.ai, 2026-12-29, with 100 GB of disk | Dollars per hour |
|---|---|
| RTX 3090 with 64 GB of RAM or more and the minimum above | 0.27 to 0.43, median 0.34 |
| Cards with 96 GB, such as the RTX PRO 6000 | from 1.10, median 1.49 |

Prices on Vast change all the time and differ from host to host, so look at the current ones. In general, for Nano, a box with a smaller card and a bit more RAM is a lot cheaper to rent than an RTX 6000 class card. The big card should be faster, since nothing has to leave it; that has not been compared here. As a guide, 250 tokens/s at $0.41 per hour (our test machine, 16 conversations at once) is about $0.46 per million tokens written.

**Before you stop or delete the machine:** a stopped one still costs disk rent, and a deleted one takes the model and your files with it.

## Install

**You need**

| | |
|---|---|
| Card | One or two RTX 3090 24 GB. Other 24 GB cards may work and are untested |
| System | Linux, NVIDIA driver and [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) 13.1 or later |
| RAM | 96 GB or more recommended, 64 GB at least. The original also ran with 58 GiB available, about a third slower |
| Processor | AVX2; 32 or more threads for the speeds above |
| Disk | 75 GB free, 100 GB is comfortable |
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
./qenano up --cards 2                    # on two RTX 3090, about three times as fast
./qenano up --mode batch                 # settings for many conversations at once
./qenano up --adapter my-finetune.zip    # with a LoRA finetune
./qenano up --vectors my-vectors/        # with steering vectors (.gguf), used only by requests that ask for them
./qenano status                          # also: stop, log, measure, calibrate
```

<a id="two-cards"></a>**Two cards:** `./qenano up --cards 2`, or `--cards 0,2` for the ones you want (numbers as in `nvidia-smi`). Both hold most of the model, so the processor and the RAM matter much less: it used one processor instead of ten here. Without `--cards` only the first card is used.
Three things need one card and are refused with the reason on two: LoRA finetunes, automatic steering (`avoid-french`) and `level`. Plain steering vectors work. Replies are not word for word those of one card, since the cards add up numbers in another order.

## The coding agent

```bash
./nanocode setup          # does all of ./qenano setup and installs the agent
cd ~/my-project
nanocode                  # opens it here and starts the engine if needed
nanocode "fix the failing test"      # with a first task;  nanocode -c  goes on with the last session
```

If `/usr/local/bin` is not writable, use the full path to `nanocode` in this folder.

**Change things:** `nanocode settings` opens a menu, or directly:

| | |
|---|---|
| `nanocode steer` | choose a steering from the list. It counts at once, also for an agent that is open |
| `nanocode steer avoid-french` (or `avoid-spanish`) | automatic: off until the model turns to French, then off again. No measurable loss of speed |
| `nanocode steer cats --strength 0.8` | always on, in every answer: fun, but it costs quality. `french` and `ocean` too |
| `nanocode steer off` | the plain model |
| `nanocode steer add DIR` | one you made with `steerlab.py gate` |
| `nanocode add my-finetune.zip`, `nanocode switch` | put a LoRA finetune on the list, load one. This restarts the engine, about a minute |
| `nanocode switch my-finetune --strength 0.7` | a finetune at 70 % |

**What is on?** The model card at the top shows the finetune and the steering at the start (`base + avoid-french`). The last line of the terminal is live: `◆ STEERING NOW` while a reply is being pushed, and how much of the last reply was. `NANOCODE_BAR=0` hides it.

How often the agent asks before it acts is in `nanocode settings` too: *ask* (the default), *accept-edits*, *smart-approve*, *auto-approve*. Use the last one only on a machine you can lose.

The steering choice applies to every program that uses the server and sends no `steering` of its own.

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
| slower than expected | the first reply after a start is always slower. If other programs were busy during the first start: `./qenano measure`. Then `./qenano calibrate` |
| `404` for a model name | use `qenano`, or the name that `./qenano status` shows with a finetune |

## More

- [Model page](docs/models/mistral-5-nano.md), [API](docs/api.md), [clients such as Claude Code](docs/clients.md), [advanced settings](docs/advanced.md)
- `bash tests/run.sh`: the tests that need neither a card nor the model
- Seven SAEs with a catalogue of every feature: Hugging Face `Levia-AI/mistral-5-nano-saes`. Experiments and raw results: GitHub `leviaai/nano-steerlab`

## What was removed, and the original

This fork runs Mistral 5 Nano on one or two cards and nothing else. The engines for other models, Windows, Docker images and converters are gone from here. For those, for three or four cards, or for support of the engine itself, go to the original: **[github.com/bpx03/QEngine](https://github.com/bpx03/QEngine)**. The full tree this fork started from is the tag `full-qengine-2.7.1-base`.

## Credits and licence

- **[QEngine](https://github.com/bpx03/QEngine)** is by Krzysztof Jagus and [its contributors](docs/contributors.md): the engine, the one-card mode, the server and the drafts are their work. If this is useful to you, [buy the author a coffee](https://buymeacoffee.com/bpx03).
- The coding agent is [Mistral Vibe](https://github.com/mistralai/mistral-vibe) (Apache-2.0) by Mistral AI, installed from PyPI and not changed; `agent/` holds only our settings.
- Fork and additions: [leviaai](https://github.com/leviaai), written with Claude Code. This is not an official QEngine release; please report problems of the fork here, not there.
- Code: [MIT](LICENSE). The model has its own licence, the Mistral 5 Ecosystem Open-Weight License: read it before wider use.
