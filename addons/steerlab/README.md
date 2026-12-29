# steerlab: from a vector somebody found to a dial

Mistral 5 Nano on one card (built and tested on an RTX 3090). You have a direction from playing with the model, or only an idea; steerlab finds the layer where it steers, takes it apart into SAE features, tries them all on questions and gives you the setting for a request.

```bash
NG=1 bash src/models/mistral5/build.sh                       # the engine (once)
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r addons/steerlab/requirements.txt
export MODEL=/path/to/Mistral-5-Nano

cd addons/steerlab
python steerlab.py setup                                      # training text for the SAEs, 3.1 GB, once
python steerlab.py find cats my_vector.gguf --concept 'cats or kittens'
python steerlab.py find pirates - --concept 'pirates'         # no vector: only the idea
python steerlab.py find french my_vector.npy --block 29 --concept 'French language' --lang fr --after 25 \
       --instruction 'Write the first sentence in English, then continue in French for the rest of the answer.'
python steerlab.py serve                                      # the server with every result
python steerlab.py say cats_b29 'How does a car engine work?' --level 2
python steerlab.py knob 0.5                                   # turns replies that are running
```

## What `find` does
1. **Matched pairs.** The model answers the same questions plainly and with the behaviour. That is the best source of a direction we found: for French, 44 of 48 answers with the facts right against 36 for a direction from web pages.
2. **Every layer at once.** One recording holds all layers; a direction is made at each, and yours is compared with them.
3. **Which layer steers** is decided on answers, never by how well a layer recognises the concept: the best recogniser did nothing when steered.
4. **Features.** The SAE of that layer (trained if there is none: 1M tokens, 25M steps, about 7 minutes) splits the direction; the smallest sets are written as vectors.
5. **Fine tuning** of strength, kick-then-hold and floor on 12 questions; the two best and "no steering" on 24 fresh ones. `result.json` holds the winner and those numbers.

An SAE helps when you want to know *what* a direction is made of or need a purer one. For steering alone, the matched-pair direction can be better; `find` tries both and keeps what works.

## Settings (environment)
`MODEL`, `STEERLAB_DATA` (default `./work`), `STEERLAB_ACTS` (recordings, 6 KB a token; `/dev/shm/x` puts them in RAM), `STEERLAB_BIN`, `STEERLAB_PORT` (18081), `STEERLAB_CPUS` (for `taskset`), `STEERLAB_DOLLARS_PER_HOUR` (prints the cost).

`sae_layers.sh TOKENS.bin 32768 100e6 26 20 30` makes large SAEs for several layers in turn and a catalogue of every feature (`tools/describe.py`).

## Good to know
- One card holds either the server or a recording; `find` switches by itself and refuses to stop a server it did not start.
- 12 and 24 questions show large effects only. Before you rely on a setting: `tools/lang_eval.py --set big` (48 questions) and `tools/stats.py`.
- The judge is the model itself without steering, and it is lenient.
- The request fields are described in `docs/advanced.md`, "Steering that changes inside a reply".
