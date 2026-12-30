# Measurements of 2026-12-30

Back to the [README](../README.md). Raw numbers: [`docs/data/2026-12-30/`](data/2026-12-30/) (the two hand-started runs with two cards, 359.6 / 682.2 and 358.9 / 690.8, are only in the table).

**Machine:** rented, 2 x RTX 3090 24 GB (PCIe 4.0 x16, no GPU P2P), Threadripper PRO 3955WX (16 cores, AVX2, one memory node, a quota of 15.4 processors), 503 GB of RAM, CUDA 13.2. Greedy, over HTTP, thinking effort low.

## Which split between processor and card is best here

One card, QEngine 2.7.3. *Share*: of 16 parts of the experts that are not on the card, how many the processor computes; the PCIe link carries the rest. One conversation: three runs. Sixteen: all tokens of one run.

| Helper threads : share | 1 conversation, tokens/s | 16 conversations |
|---|---|---|
| none (the card fetches everything) | 114 to 120, again at the end 115 to 119 | 158, 157 |
| 8 : 16 (the processor computes everything) | 106 to 111 | 140 |
| 8 : 13 | 116 to 121 | 163 |
| 8 : 11 (the split that won on our EPYC) | 121 to 126 | 171 |
| **8 : 8** | **123 to 128** | **193** |
| 8 : 6 | 121 to 126 | 186 |
| 8 : 4 | 117 to 122 | 175 |

- The EPYC's split was about 11 % slower here with 16 conversations than the best one. Letting the processor do everything was slower than not using it.
- The measurement of the first start (`tools/lane_probe.cpp`, about 8 seconds, without the model) chose 7 or 8 when nothing else was running. With other work on the host it was off by 1 to 3; `./qenano measure` repeats it.
- Not measured: a desktop with two memory channels, such as a Ryzen 9950X. The choice for such machines is tested on described machines only.

## QEngine 2.7.1 against 2.7.3

One card, the same prompts: 17 of 17 greedy replies were the same text in both (6 plain, 8 with steering vectors on or beside them, 3 with a LoRA finetune). The 6 plain ones were the same with and without helper threads.

| 500-token replies, tokens/s | 1 conversation | 16 conversations |
|---|---|---|
| 2.7.1, no helpers | 103, 108 | 151, 154 |
| 2.7.3, no helpers | 105, 112 | 151, 154 |
| 2.7.3, measured split | 119, 121, 121 | 187, 189, 190 |

## One card and two

| 500-token replies, tokens/s | 1 conversation | 16 conversations | processors in use |
|---|---|---|---|
| one card, measured split | 119 to 121 | 187 to 190 | 9.7 |
| two cards | 357, 359, 360 | 671, 682, 691 | 1.2 |
