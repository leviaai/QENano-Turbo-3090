// One LoRA adapter merged into the checkpoint's bf16 projections at the start, in front of every packing step (load.cuh). Host code only.
// M5_ADAPTER=FILE: a file written by tools/nanoctl.py (validated, native names): <native weight>.lora_A [r, in], .lora_B [out, r], .lora_scale [1], all F32.
// W'[out, in] = W + scale * (B @ A), summed in fp32 a few rows at a time and rounded once to bf16. The checkpoint's mapping is never written:
// a matrix with FP8 scales (.qscale_weight) gets new ones for its new values, by the rule that gives all 112 scale tensors of the published checkpoint bit for bit.
// the merged matrix lives in a buffer of its own that takes the tensor's place (SafeTensors::put), so load_card and load_own both read it.
#pragma once
#include "../../common/load_safetensors.h"

#include <memory>
#include <string>
#include <vector>

namespace m5 {
struct LoraMerged {
    std::vector<std::unique_ptr<float[]>> scales;
    std::vector<std::unique_ptr<uint16_t[]>> buf;          // must outlive every reader of the SafeTensors
    int tensors = 0, changed = 0, rescaled = 0;                          // matrices merged; those of them with at least one bf16 value that differs
    size_t bytes = 0;
};
uint16_t bf16_round(float x);                              // to nearest, ties to even
// W + scale * B @ A for the rows [r0, r1); W, out: [R][C] bf16; a: [r][C], b: [R][r]. True if a value changed
bool lora_rows(const uint16_t* W, uint16_t* out, long long C, long long r0, long long r1, const float* a, const float* b, int r, float scale);
float fp8_scale(float most);                               // of a block of 32 whose largest magnitude is `most`: the smallest power of two with most <= 448 * it
bool lora_target(const std::string& native);               // the weights that an adapter may change
void lora_merge(SafeTensors& st, const std::string& file, LoraMerged& m);   // throws, before anything is replaced, if any tensor of the file cannot be used
}
