// What this machine can do for the experts that are not on the card: how many a second the processor computes, how many a second the PCIe link carries, and both at the same time, for they share the
// RAM. The launcher (tools/portable.py) picks M5_LANE_WORKERS and M5_LANE_SHARE from it. It runs the engine's own code for an expert (moe_lane_step.cpp) on made-up weights that no cache holds,
// so cores, AVX form, memory channels and clocks are all in the number. The card is asked through the driver alone (libcuda.so.1): no toolkit, no model. A few seconds.
//   g++ -O2 -std=c++20 -ffp-contract=off -Isrc/models/mistral5 tools/lane_probe.cpp src/models/mistral5/moe_lane.cpp src/models/mistral5/moe_lane_step.cpp -lpthread -ldl -o lane_probe
//   lane_probe WORKERS[,WORKERS..] [USES of a layer, 4] [seconds a measurement, 0.5] [GiB of weights, 1.25] [of 16 rows of an expert, how many are active, 3]     -> one line of JSON
#include "moe_lane.h"
#include "moe_lane_step.h"
#include <dlfcn.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
using namespace m5;
using namespace m5::lstep;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double middle(double a, double b, double c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }   // of three short measurements: something else that runs for a moment does not count
static uint64_t rnd(uint64_t& s) { s ^= s << 13, s ^= s >> 7, s ^= s << 17; return s; }
constexpr size_t EXPERT = 2 * HALF;

struct Link {                                             // copies of whole experts to the card, in random order, through the driver
    bool ok = false; std::string why = "no libcuda.so.1";
    void *ctx = nullptr, *st = nullptr; unsigned long long dst = 0;
    int (*cur)(void*) = nullptr, (*cp)(unsigned long long, const void*, size_t, void*) = nullptr, (*sync)(void*) = nullptr;
    static constexpr int DEEP = 16;
    Link(char* w, size_t bytes) {
        void* l = dlopen("libcuda.so.1", RTLD_NOW);
        if (!l) return;
        auto f = [&](auto& p, const char* n) { p = (std::remove_reference_t<decltype(p)>)dlsym(l, n); return p != nullptr; };
        int (*init)(unsigned), (*dev)(int*, int), (*mk)(void**, unsigned, int), (*al)(unsigned long long*, size_t), (*reg)(void*, size_t, unsigned), (*str)(void**, unsigned);
        if (!f(init, "cuInit") || !f(dev, "cuDeviceGet") || !f(mk, "cuCtxCreate_v2") || !f(al, "cuMemAlloc_v2") || !f(reg, "cuMemHostRegister_v2") || !f(str, "cuStreamCreate") || !f(cur, "cuCtxSetCurrent") ||
            !f(cp, "cuMemcpyHtoDAsync_v2") || !f(sync, "cuStreamSynchronize")) { why = "the driver lacks a function"; return; }
        int d = 0, e = 0;
        if ((e = init(0)) || (e = dev(&d, 0)) || (e = mk(&ctx, 0, d)) || (e = al(&dst, EXPERT)) || (e = reg(w, bytes, 0)) || (e = str(&st, 0))) { why = "driver error " + std::to_string(e); return; }
        ok = true, why = "";
    }
    double run(const char* w, int n, const std::atomic<bool>& stop, double most) {   // experts a second
        cur(ctx);
        uint64_t s = 88172645463325252ull;
        long k = 0;
        const double t0 = now();
        while (!stop.load() && now() - t0 < most) {
            for (int i = 0; i < DEEP; i++) if (cp(dst, w + (rnd(s) % n) * EXPERT, EXPERT, st)) { ok = false, why = "a copy failed"; return 0; }
            if (sync(st)) { ok = false, why = "a copy failed"; return 0; }
            k += DEEP;
        }
        return k / (now() - t0);
    }
};

int main(int argc, char** argv) {
    std::vector<int> ws;
    for (const char* p = argc > 1 ? argv[1] : "8"; *p;) { char* q; const long v = strtol(p, &q, 10); if (q == p) break; if (v > 0 && v <= 64) ws.push_back((int)v); p = *q ? q + 1 : q; }
    const int uses = argc > 2 ? atoi(argv[2]) : 4;
    const double sec = argc > 3 ? atof(argv[3]) : .5, gib = argc > 4 ? atof(argv[4]) : 1.25;
    const int act16 = argc > 5 ? atoi(argv[5]) : 3;
    const int n = (int)(gib * 1073741824. / EXPERT);
    if (ws.empty() || uses < 1 || uses > Batch::MAXU || n < 8 || !(sec > 0)) { fprintf(stderr, "lane_probe WORKERS[,WORKERS..] [USES] [SECONDS] [GIB] [ACTIVE OF 16]\n"); return 2; }
    if (form_best() == SCALAR) { printf("{\"error\": \"no AVX2\"}\n"); return 1; }
    const size_t bytes = n * EXPERT;
    char* w = (char*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (w == MAP_FAILED) { printf("{\"error\": \"no memory\"}\n"); return 1; }
    madvise(w, bytes, MADV_HUGEPAGE);
    {   // random codes; scales so that the sums stay in the range of real ones, and the rows that shall not be active get the scale 0
        std::vector<std::thread> th;
        for (int t = 0; t < 8; t++) th.emplace_back([&, t] {
            uint64_t s = 1234567 + 977 * t;
            for (int x = t; x < n; x += 8) {
                uint64_t* q = (uint64_t*)(w + x * EXPERT);
                for (size_t i = 0; i < EXPERT / 8; i++) q[i] = rnd(s);
                uint8_t *a = (uint8_t*)q, *b = a + HALF;
                for (int r = 0; r < ROWS; r++) for (int k = 0; k < NB1; k++) a[w1_scale(r, k)] = (r * 7 + x) % 16 < 2 * act16 ? 120 : 0;   // (half of the rows with a scale are negative)
                for (int r = 0; r < LATS; r++) for (int p = 0; p < NB2; p++) b[w2_scale(r, p)] = 120;
            }
        });
        for (auto& t : th) t.join();
    }
    std::vector<uint16_t> lat(LATS);
    { uint64_t s = 99; for (auto& v : lat) v = f2b(((int)(rnd(s) % 2001) - 1000) * 1e-3f); }
    Link link(w, bytes);
    std::vector<Work> work(Batch::MAXU);
    std::vector<float> out((size_t)Batch::MAXU * LATS);
    std::vector<uint8_t> flag(Batch::MAXU);
    long bad = 0;
    auto lane_run = [&](lane::Lane& L, int workers, double secs) {   // experts a second, as the placer runs them (moe_placer.cuh lane_begin, lane_end)
        Batch b;
        b.w = work.data();
        uint64_t s = 362436069;
        std::vector<Use> u(uses);
        long k = 0;
        const double t0 = now();
        while (now() - t0 < secs) {
            for (int i = 0; i < uses; i++) { const uint8_t* q = (const uint8_t*)w + (rnd(s) % n) * EXPERT; u[i] = Use{q, q + HALF, lat.data(), .25f, i & 1, &out[(size_t)i * LATS], &flag[i]}; }
            lane::List* l = L.submit_calls(Batch::call1, &b, b.begin(u.data(), uses, workers, form_best()), true);
            while (!l->ready.load()) if (!L.work()) _mm_pause();
            L.release(l);
            if (const int m = b.mid(); m > 0) {
                l = L.submit_calls(Batch::call2, &b, m, true);
                while (!l->ready.load()) if (!L.work()) _mm_pause();
                L.release(l);
            }
            b.end(), bad += b.errors, k += uses;
        }
        return k / (now() - t0);
    };
    const std::atomic<bool> never{false};
    double alone = 0;
    if (link.ok) { double v[3]; link.run(w, n, never, .15); for (double& x : v) x = link.run(w, n, never, sec / 2); alone = middle(v[0], v[1], v[2]); }   // (the first copies wake the link up)
    printf("{\"form\": \"%s\", \"expert_mb\": %.3f, \"uses\": %d, \"link_error\": \"%s\", \"link_alone\": %.1f, \"runs\": [", form_name(form_best()), EXPERT / 1e6, uses, link.why.c_str(), alone);
    for (size_t i = 0; i < ws.size(); i++) {
        lane::Cfg c;
        c.workers = ws[i];
        lane::Lane L(c);
        lane_run(L, ws[i], .1);
        const double a = lane_run(L, ws[i], sec / 2);
        double both[3] = {}, lk[3] = {};
        if (link.ok) for (int k = 0; k < 3; k++) {
            std::atomic<bool> stop{false};
            std::thread t([&] { lk[k] = link.run(w, n, stop, 60); });
            both[k] = lane_run(L, ws[i], sec / 2), stop = true;
            t.join();
        }
        printf("%s{\"workers\": %d, \"lane_alone\": %.1f, \"lane\": %.1f, \"link\": %.1f}", i ? ", " : "", ws[i], a, middle(both[0], both[1], both[2]), middle(lk[0], lk[1], lk[2]));
    }
    printf("], \"flagged\": %ld}\n", bad);
    return 0;
}
