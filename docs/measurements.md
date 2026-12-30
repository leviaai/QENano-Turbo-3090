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

500-token replies, all tokens of all conversations per second. One card with the measured split; two cards with `--cards 2`.

| Conversations at once | One card | Two cards |
|---|---|---|
| 1 | 119 to 121 | 357 to 370 (five runs) |
| 4 | 137 | 531 |
| 8 | 166 | 624 |
| 16 | 187 to 190 | 671 to 704 (four runs) |
| processors in use | 9.7 | 1.1 to 1.2 |

**Long prompts** that the server has not seen (source code and documentation, two of each size), then the speed of a short answer behind them:

| Prompt, tokens | One card: first token after | reads, tokens/s | writes behind it | Two cards: first token after | reads | writes behind it |
|---|---|---|---|---|---|---|
| about 10,000 (9,365 to 12,969) | 3.1, 3.2 s | 3,070 to 3,280 | 87 to 119 | 1.3, 1.6 s | 7,780 to 8,130 | 304 to 320 |
| about 40,000 (33,737 to 48,429) | 10.1, 10.3 s | 4,250 to 4,720 | 119 to 129 | 3.8, 5.0 s | 8,930 to 9,000 | 297 to 307 |
| about 120,000 (106,640 to 138,847) | 23.7, 29.1 s | 4,510 to 4,520 | 128 to 132 | 11.5, 15.3 s | 9,100 to 9,240 | 276 to 284 |

The rows with 4 and 8 conversations and the long prompts were measured while a download ran on the machine (about one processor).
