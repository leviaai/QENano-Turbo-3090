#include "load_lora.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

namespace m5 {
static float widen(uint16_t u) { const uint32_t w = (uint32_t)u << 16; float v; memcpy(&v, &w, 4); return v; }

uint16_t bf16_round(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

float fp8_scale(float most) {
    if (!(most > 0.f)) return 1.f;
    int e = std::ilogb(most) - 8;
    if (std::ldexp(448.f, e) < most) e++;
    return std::ldexp(1.f, std::max(e, -126));
}

bool lora_rows(const uint16_t* W, uint16_t* out, long long C, long long r0, long long r1, const float* a, const float* b, int r, float scale) {
    std::vector<float> d(C);
    bool diff = false;
    for (long long i = r0; i < r1; i++) {
        std::fill(d.begin(), d.end(), 0.f);
        for (int k = 0; k < r; k++) {
            const float f = scale * b[i * r + k];
            if (f == 0.f) continue;
            const float* q = a + (long long)k * C;
            for (long long j = 0; j < C; j++) d[j] += f * q[j];
        }
        for (long long j = 0; j < C; j++) {
            const uint16_t w = W[i * C + j], n = d[j] == 0.f ? w : bf16_round(widen(w) + d[j]);   // no delta: the same bits, -0 too
            if ((n & 0x7f80) == 0x7f80) throw std::runtime_error("mistral5: adapter: a merged weight is not finite");
            out[i * C + j] = n, diff |= n != w;
        }
    }
    return diff;
}

bool lora_target(const std::string& s) {                   // dense text projections; not the routed experts, their gate, the indexer, embeddings, head, MTP layer or vision
    int n = -1;
    if (sscanf(s.c_str(), "layers.%d.", &n) != 1 || n < 0) return false;
    for (const char* t : {"attention.wq", "attention.wk", "attention.wv", "attention.wo", "attention.wo_gate", "attention.w_beta", "attention.w_decay", "routed_expert_down_proj", "routed_expert_up_proj",
                          "shared_experts.w1", "shared_experts.w2", "ffn.ffn.w1", "ffn.ffn.w2"})
        if (s == "layers." + std::to_string(n) + "." + t + ".weight") return true;
    return false;
}

void lora_merge(SafeTensors& st, const std::string& file, LoraMerged& m) {
    SafeTensors ad;
    ad.open(file);
    const auto bad = [&](const std::string& why) { throw std::runtime_error("mistral5: adapter " + file + ": " + why); };
    struct Job { std::string name; const TensorInfo *w, *q; std::vector<float> a, b; float scale; int r; };
    std::vector<Job> jobs;
    const auto floats = [&](const std::string& n) {
        const TensorInfo& t = ad.get(n);
        size_t c = 1;
        for (long long d : t.shape) { if (d <= 0 || d > (1 << 20)) bad(n + ": bad shape"); c *= (size_t)d; if (c > (1u << 30)) bad(n + ": too large"); }
        if (t.dtype != "F32" || t.nbytes != c * 4) bad(n + ": must be F32 of the size of its shape");
        std::vector<float> v(c);
        memcpy(v.data(), t.data, t.nbytes);
        for (float x : v) if (!std::isfinite(x)) bad(n + ": a value is not finite");
        return v;
    };
    std::map<std::string, int> parts;                      // every tensor of the file belongs to a full triple
    for (const std::string& n : ad.names()) {
        const size_t p = n.rfind('.');
        const std::string base = n.substr(0, p), leaf = p == std::string::npos ? "" : n.substr(p + 1);
        const int bit = leaf == "lora_A" ? 1 : leaf == "lora_B" ? 2 : leaf == "lora_scale" ? 4 : 0;
        if (!bit) bad("unknown tensor " + n);
        parts[base] |= bit;
    }
    if (parts.empty()) bad("holds no tensors");
    for (const auto& [n, have] : parts) {
        if (!lora_target(n)) bad(n + " is not a weight that an adapter may change");
        if (have != 7) bad(n + ": lora_A, lora_B and lora_scale must all be there");
        if (!st.has(n)) bad("the checkpoint has no tensor " + n);
        const TensorInfo& w = st.get(n);
        if (w.dtype != "BF16" || w.shape.size() != 2 || w.nbytes != (size_t)(w.shape[0] * w.shape[1] * 2)) bad(n + ": not a plain bf16 matrix in the checkpoint");
        const std::string qn = n.substr(0, n.size() - 7) + ".qscale_weight";
        const TensorInfo* q = st.has(qn) ? &st.get(qn) : nullptr;
        if (q && (q->dtype != "F32" || w.shape[1] % 32 || q->shape != std::vector<long long>{w.shape[0], w.shape[1] / 32})) bad(qn + ": not one F32 scale for 32 inputs");
        const auto &sa = ad.get(n + ".lora_A").shape, &sb = ad.get(n + ".lora_B").shape, &ss = ad.get(n + ".lora_scale").shape;
        if (sa.size() != 2 || sb.size() != 2 || ss != std::vector<long long>{1} || sa[1] != w.shape[1] || sb[0] != w.shape[0] || sa[0] != sb[1] || sa[0] < 1 || sa[0] > 256)
            bad(n + ": the factors do not fit a matrix of " + std::to_string(w.shape[0]) + " x " + std::to_string(w.shape[1]));
        jobs.push_back({n, &w, q, floats(n + ".lora_A"), floats(n + ".lora_B"), floats(n + ".lora_scale")[0], (int)sa[0]});
    }
    std::vector<std::pair<std::string, TensorInfo>> done;
    LoraMerged out;
    const unsigned nt = std::clamp(std::thread::hardware_concurrency() / 4, 1u, 16u);
    for (const Job& j : jobs) {
        const long long R = j.w->shape[0], C = j.w->shape[1];
        std::unique_ptr<uint16_t[]> p(new uint16_t[(size_t)R * C]);
        std::unique_ptr<float[]> qs(j.q ? new float[(size_t)R * C / 32] : nullptr);
        std::atomic<bool> diff{false}, fail{false};
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nt; t++) th.emplace_back([&, t] {
            const long long r0 = R * t / nt, r1 = R * (t + 1) / nt;
            try {
                if (lora_rows((const uint16_t*)j.w->data, p.get(), C, r0, r1, j.a.data(), j.b.data(), j.r, j.scale)) diff = true;
                if (j.q) for (long long i = r0 * C / 32; i < r1 * C / 32; i++) {
                    float most = 0;
                    for (int k = 0; k < 32; k++) most = std::max(most, std::fabs(widen(p[i * 32 + k])));
                    qs[i] = fp8_scale(most);
                }
            }
            catch (...) { fail = true; }
        });
        for (auto& t : th) t.join();
        if (fail) bad(j.name + ": a merged weight is not finite");
        TensorInfo t = *j.w;
        t.data = (const char*)p.get();
        done.emplace_back(j.name, t);
        if (j.q) {
            TensorInfo s = *j.q;
            s.data = (const char*)qs.get(), out.rescaled++, out.bytes += s.nbytes;
            done.emplace_back(j.name.substr(0, j.name.size() - 7) + ".qscale_weight", s);
            out.scales.push_back(std::move(qs));
        }
        out.buf.push_back(std::move(p)), out.tensors++, out.changed += diff, out.bytes += t.nbytes;
    }
    for (const auto& [n, t] : done) st.put(n, t);
    m = std::move(out);
}
}
