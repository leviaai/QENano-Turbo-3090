# Trial: DeepSeek V4.1 Flash on two RTX 3090

**It runs, it is not part of this fork.** On 2026-12-30 the 1214 checkpoint ([UD-IQ2_XXS for QEngine](https://huggingface.co/bpx03/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-QEngine), 343 GB) ran on two RTX 3090 with the DeepSeek engine of QEngine 2.7.3, first with QEngine's server, then with the server of this repository, unchanged. To use it, take [QEngine](https://github.com/bpx03/QEngine): `./start.sh deepseek --cards 0,1`.

Machine: Threadripper PRO 3955WX (AVX2 only, 15 processors allowed), PCIe 4.0 x16, no GPU P2P, cards at 350 W. It took 298 GiB of RAM: about 150 GiB of that is the model's Engram tables, which were held in RAM because the disk was too small. Greedy, one conversation, one run each unless noted.

**2,000-token replies**, tokens/s:

| Setting | code | prose | mixed |
|---|---|---|---|
| context 278,528, 14 threads (two runs) | 38.8, 33.9 | 35.4, 31.5 | 33.6, 31.0 |
| the same with `--kv-bits 4`, 15 threads | 41.2 | 36.9 | 35.2 |
| context 32,768, `--kv-bits 4`, 15 threads, `--route-margin 0.05` (changes the model's answers a little) | **52.1** | **41.9** | **42.4** |

**Reading new prompts** (`--kv-bits 4`, 15 threads): 53,364 tokens 1,426 tokens/s, 130,465 tokens 1,616, 215,935 tokens 1,556 (139 s to the first token).

For comparison, [a run published for another engine](https://x.com/RubenTorney/status/2138320504045830240) (Strata 0.2.47, two RTX 3090, a smaller quantization, IQ1_S) gives 58.3 tokens/s for 2,000 tokens and 2,950 to 3,330 for reading 64K to 256K. This trial did not reach that. Other quantization, other prompts and another machine, so it does not rank the engines.

**What limits it here:** most experts do not fit on two cards and run on the processor. The cards were busy about half of the time, and 10 threads instead of 14 cost 12 to 21 %. QEngine's own figures for two RTX 3090 without P2P are 82 (code) and 53 (prose), for 256-token replies on a processor with AVX-512.

**What adding it would take:** about 41,000 lines from QEngine (108 files), its CMake build next to ours, and support in `./qenano` for a second model. The server already has the code. A build inside this repository has not been tried. Raw numbers: [deepseek.jsonl](data/2026-12-30/deepseek.jsonl).
