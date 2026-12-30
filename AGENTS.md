# QENano Turbo 3090: notes for coding agents

Fork of https://github.com/bpx03/QEngine (2.7.3) for one model, Mistral 5 Nano, on one RTX 3090 (or two: `up --cards 2`), Linux.

| Path | Holds |
|---|---|
| `qenano` | setup, start, stop, test, speed |
| `src/models/mistral5/` | the engine; read its `AGENTS.md` first. One library (`build_mistral5/`) for 1 to 4 cards; the launcher starts it on one, or two with `--cards` |
| `src/common/` | shared code of the original |
| `server/` | HTTP server (`AGENTS.md`); `qe_capi.h` is the C API. Code for other models is still in it, unused, to keep merges from the original simple |
| `tools/portable.py`, `tools/nanoctl.py` | settings for this machine; the running server, adapters |
| `nanocode`, `agent/`, `tools/finetunes.py`, `tools/steer.py` | the coding agent (Mistral Vibe with our settings), its finetune and steering menus |
| `steering/` | the vectors and `presets.json` that `nanocode steer` offers |
| `addons/steerlab/` | vectors, SAEs, steering features |
| `compat/` | fingerprint and checksums of the one supported checkpoint |
| `tests/run.sh` | all tests without a card; `LONG=1` adds the slow ones |

- An engine change: compare greedy replies before and after, and run `./qenano speed` on an idle machine, more than once.
- Never leave a server running that you did not start; one card holds one server.
- Do not commit models, builds, recordings or adapters.
