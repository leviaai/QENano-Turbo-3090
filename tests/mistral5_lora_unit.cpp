// The merge of a LoRA adapter (src/models/mistral5/load_lora.cpp): arithmetic, untouched bits, and every reason to refuse a file.
// g++ -O2 -std=c++20 tests/mistral5_lora_unit.cpp src/models/mistral5/load_lora.cpp src/common/load_safetensors.cpp -lpthread -o /tmp/t && /tmp/t DIR
#include "../src/models/mistral5/load_lora.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
using namespace m5;
static int fails = 0, checks = 0;
#define OK(x) do { checks++; if (!(x)) fails++, printf("FAIL line %d: %s\n", __LINE__, #x); } while (0)
static float f(uint16_t u) { uint32_t w = (uint32_t)u << 16; float v; memcpy(&v, &w, 4); return v; }
struct T { std::string name, dtype; std::vector<long long> shape; std::string raw; };
static std::string b16(const std::vector<float>& v) { std::string s; for (float x : v) { uint16_t u = bf16_round(x); s.append((char*)&u, 2); } return s; }
static std::string f32(const std::vector<float>& v) { return std::string((const char*)v.data(), v.size() * 4); }
static std::string save(const std::string& p, const std::vector<T>& ts) {
    std::string h = "{", d;
    for (const T& t : ts) {
        h += (h.size() > 1 ? "," : "") + ("\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[");
        for (size_t i = 0; i < t.shape.size(); i++) h += (i ? "," : "") + std::to_string(t.shape[i]);
        h += "],\"data_offsets\":[" + std::to_string(d.size()) + "," + std::to_string(d.size() + t.raw.size()) + "]}", d += t.raw;
    }
    h += "}";
    const uint64_t n = h.size();
    std::ofstream o(p, std::ios::binary);
    o.write((const char*)&n, 8), o << h << d;
    return p;
}
int main(int, char** v) {
    const std::string D = v[1], W = "layers.0.attention.wq.weight", Q = "layers.4.attention.wq.weight";
    const std::vector<float> w = {1, 2, 0, 0, -1, 1}, a = {1, 0, -1, 0, 1, 2}, b = {2, -1, 1, 3}, want = {5, 0, -8, 2, 5, 11};
    const std::string base = save(D + "/base.st", {{W, "BF16", {2, 3}, b16(w)}, {Q, "BF16", {2, 3}, b16(w)}, {"layers.4.attention.wq.qscale_weight", "F32", {2, 1}, f32({1, 1})}, {"norm.weight", "BF16", {3}, b16({1, 1, 1})}});
    auto ad = [&](const std::string& n, std::vector<float> A, std::vector<float> B, float s) { return std::vector<T>{{n + ".lora_A", "F32", {2, 3}, f32(A)}, {n + ".lora_B", "F32", {2, 2}, f32(B)}, {n + ".lora_scale", "F32", {1}, f32({s})}}; };
    auto merge = [&](const std::vector<T>& t, LoraMerged& m, SafeTensors& st) { st.open(base); lora_merge(st, save(D + "/ad.st", t), m); };
    {   // the fixture of the brief, against the matrix and against base(x) + scale * (x A^T) B^T
        SafeTensors st; LoraMerged m; merge(ad(W, a, b, 2), m, st);
        const uint16_t* p = (const uint16_t*)st.get(W).data;
        for (int i = 0; i < 6; i++) OK(f(p[i]) == want[i]);
        const float x[3] = {2, 1, 1}, y[2] = {2, 20};
        for (int i = 0; i < 2; i++) OK(f(p[i * 3]) * x[0] + f(p[i * 3 + 1]) * x[1] + f(p[i * 3 + 2]) * x[2] == y[i]);
        OK(m.tensors == 1 && m.changed == 1 && m.bytes == 12);
        SafeTensors s2; s2.open(base);
        OK(!memcmp(s2.get(W).data, b16(w).data(), 12));   // the file keeps its bytes
        OK(!memcmp(st.get(Q).data, b16(w).data(), 12));   // the neighbour too
    }
    { SafeTensors st; LoraMerged m; merge(ad(W, a, b, 0), m, st); OK(m.changed == 0 && !memcmp(st.get(W).data, b16(w).data(), 12)); }
    { SafeTensors st; LoraMerged m; merge(ad(W, a, {0, 0, 0, 0}, 2), m, st); OK(m.changed == 0 && !memcmp(st.get(W).data, b16(w).data(), 12)); }
    { uint16_t z[1] = {0x8000}, o[1]; const float A[1] = {0}, B[1] = {1}; OK(!lora_rows(z, o, 1, 0, 1, A, B, 1, 1.f) && o[0] == 0x8000); }   // -0 stays
    OK(bf16_round(1.f) == 0x3f80 && bf16_round(1.00390625f) == 0x3f80 && bf16_round(1.01171875f) == 0x3f82 && bf16_round(-1.01171875f) == 0xbf82);   // ties to even
    {   // sizes that do not divide by the threads, several ranks, against double sums
        std::mt19937 g(7); std::normal_distribution<float> N(0, .02f);
        for (int r : {1, 2, 16}) {
            const int R = 37, C = 53;
            std::vector<float> ww(R * C), A(r * C), B(R * r);
            for (float& x : ww) x = f(bf16_round(N(g)));
            for (float& x : A) x = N(g);
            for (float& x : B) x = N(g) * 30;
            const std::string bw = b16(ww);
            std::vector<uint16_t> o(R * C);
            lora_rows((const uint16_t*)bw.data(), o.data(), C, 0, 19, A.data(), B.data(), r, 1.5f), lora_rows((const uint16_t*)bw.data(), o.data(), C, 19, R, A.data(), B.data(), r, 1.5f);
            int off = 0;
            for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) {
                double d = ww[i * C + j]; for (int k = 0; k < r; k++) d += 1.5 * B[i * r + k] * A[k * C + j];
                const int u = o[i * C + j], x = bf16_round((float)d); off = std::max(off, std::abs(u - x));
            }
            OK(off <= 1);
        }
    }
    auto no = [&](const char* what, std::vector<T> t) {
        SafeTensors st; LoraMerged m; bool threw = false;
        try { merge(t, m, st); } catch (const std::exception& e) { threw = true; printf("  refused (%s): %s\n", what, e.what()); }
        OK(threw); OK(!memcmp(st.get(W).data, b16(w).data(), 12));
    };
    auto g = ad(W, a, b, 2);
    { auto t = g; t.erase(t.begin() + 1); no("no B", t); }
    { auto t = g; t.pop_back(); no("no scale", t); }
    { auto t = g; t[0].raw = f32({1, 0, NAN, 0, 1, 2}); no("NaN", t); }
    { auto t = g; t[1].shape = {4, 1}; no("shape", t); }
    { auto t = g; t.push_back({"layers.0.attention.wq.bias", "F32", {1}, f32({1})}); no("extra tensor", t); }
    { auto t = g; t[0].dtype = "F16"; no("dtype", t); }
    no("not a target", ad("norm.weight", a, b, 2));
    no("not in the checkpoint", ad("layers.99.attention.wq.weight", a, b, 2));
    no("scales of another shape", ad(Q, a, b, 2));
    no("router", ad("layers.0.gate.weight", a, b, 2));
    no("empty", {});
    { auto t = ad(Q, a, b, 2); t.insert(t.begin(), g.begin(), g.end()); no("one good, one bad: nothing replaced", t); }
    { auto t = g; t[2].raw = f32({3e38f}); t[1].raw = f32({3e38f, 3e38f, 3e38f, 3e38f}); no("overflow", t); }
    for (const char* n : {"layers.0.attention.wq.weightx", "layers.00.attention.wq.weight", "layers.0.attention.wz.weight", "xlayers.0.attention.wq.weight", "layers.0.experts.1.w1.weight"}) OK(!lora_target(n));
 
    {   // FP8 scales: the rule at its edges, new ones for a merged matrix, the old ones for no delta
        OK(fp8_scale(448) == 1 && fp8_scale(449) == 2 && fp8_scale(224) == .5f && fp8_scale(225) == 1 && fp8_scale(0) == 1 && fp8_scale(1.75f) == 1.f / 256 && fp8_scale(1.7578125f) == 1.f / 128);
        const std::string n = "layers.7.shared_experts.w1.weight", q = "layers.7.shared_experts.w1.qscale_weight";
        std::vector<float> x(128, 1.f), A(64, 0.f); x[70] = 3;
        A[33] = 1;
        const std::string p = save(D + "/q.st", {{n, "BF16", {2, 64}, b16(x)}, {q, "F32", {2, 2}, f32({fp8_scale(1), fp8_scale(1), fp8_scale(3), fp8_scale(1)})}});
        for (float s : {0.f, 6.f}) {
            SafeTensors st; LoraMerged m; st.open(p);
            const std::string was(st.get(q).data, 16);
            lora_merge(st, save(D + "/ad.st", {{n + ".lora_A", "F32", {1, 64}, f32(A)}, {n + ".lora_B", "F32", {2, 1}, f32({1, 0})}, {n + ".lora_scale", "F32", {1}, f32({s})}}), m);
            const float* z = (const float*)st.get(q).data;
            OK(m.rescaled == 1 && z[0] == fp8_scale(1) && z[1] == fp8_scale(s ? 7 : 1) && z[2] == fp8_scale(3) && z[3] == fp8_scale(1));
            OK(s || !memcmp(z, was.data(), 16));
        }
    }
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
