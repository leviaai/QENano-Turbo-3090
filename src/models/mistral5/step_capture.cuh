// SAE work: what the mixer behind a block reads (its mix of the three streams), of every prompt row, as fp16. Piece of engine.cu. The hook is in Prefill::coll.
struct Engine::Impl::Cap { std::vector<int> at; int rows = 0; __half *dev = nullptr, *host = nullptr; };
template <int = 0> __global__ void k_cap(const float* R, __half* o, float a, float b, float c, int n) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const float* q = R + (size_t)r * 3 * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) o[(size_t)r * H + i] = __float2half_rn(a * q[i] + b * q[H + i] + c * q[2 * H + i]);
}
void Engine::Impl::cap_init() {
    cap.reset(new Cap);
    cap->at = cfg.capture, cap->rows = cfg.chunk;
    const size_t n = cap->at.size() * (size_t)cap->rows * H;
    for (int b : cap->at) MCHECK(b >= 0 && b + 1 < (int)blocks.size(), "--capture: block %d of %zu", b, blocks.size());
    c[0].use();
    cap->dev = c[0].mal<__half>(n);
    CU(cudaHostAlloc((void**)&cap->host, n * 2, cudaHostAllocPortable));
}
void Engine::Impl::cap_rows(cudaStream_t s, const float* R, int wb, int at, int n, const float* mix) {
    for (size_t j = 0; j < cap->at.size(); j++) if (cap->at[j] == wb) {
        const size_t o = (j * cap->rows + at) * (size_t)H;
        k_cap<><<<n, 256, 0, s>>>(R, cap->dev + o, mix[0], mix[1], mix[2], n);
        CU(cudaMemcpyAsync(cap->host + o, cap->dev + o, (size_t)n * H * 2, cudaMemcpyDeviceToHost, s));
    }
}
// ids: int32 tokens; windows of win tokens, each from an empty state. DIR/b<block>.f16: [rows][H], row i: behind token i
void Engine::capture(const std::string& ids, const std::string& dir, int win) {
    Impl& e = *m;
    MCHECK(e.cap && win > 1 && win <= e.cfg.chunk && win < e.cfg.ctx, "--capture: window of %d, chunk %d", win, e.cfg.chunk);
    std::ifstream f(ids, std::ios::binary | std::ios::ate);
    MCHECK(f.good(), "cannot open %s", ids.c_str());
    std::vector<int> t((size_t)f.tellg() / 4);
    f.seekg(0), f.read((char*)t.data(), t.size() * 4);
    std::vector<std::unique_ptr<std::ofstream>> o;
    for (int b : e.cap->at) o.emplace_back(new std::ofstream(dir + "/b" + std::to_string(b) + ".f16", std::ios::binary));
    double s = 0; size_t n = 0; const double t0 = now_s();
    for (size_t a = 0; a + win <= t.size(); a += win) {
        std::vector<int> w(t.begin() + a, t.begin() + a + win);
        w.push_back(2);                                  // the last token goes through a decode step, which never comes
        s += prefill_prompts({w});
        for (size_t j = 0; j < o.size(); j++) { o[j]->write((const char*)(e.cap->host + j * e.cap->rows * (size_t)H), (size_t)win * H * 2); MCHECK(o[j]->good(), "cannot write to %s", dir.c_str()); }
        n += win;
        if (n / win % 32 == 0) printf("captured %zu tokens, %.0f tok/s\n", n, n / (now_s() - t0)), fflush(stdout);
    }
    printf("captured %zu tokens in %.1f s: %.0f tok/s (the engine alone %.0f)\n", n, now_s() - t0, n / (now_s() - t0), n / s);
}
