// Activation steering ([m5-steer]): the vectors on the cards and the choice of every sequence. Piece of engine.cu. The projection itself: kernels/steer.cuh.
// The host keeps the same table (Impl::str), by which steps and chunks without a steered sequence take the graphs and kernels without a vector
int Engine::model_blocks() { return (int)make_blocks().size(); }
void Engine::Impl::steer_init() {                        // before any step is captured: the graphs hold the addresses
    if (cfg.steer.empty()) return;
    const size_t nb = blocks.size(), nv = cfg.steer.size() / (2 * nb * H);
    MCHECK(nv && cfg.steer.size() == nv * 2 * nb * H && cfg.steer0.vec < (int)nv, "steering vectors: %zu values, %zu per vector", cfg.steer.size(), 2 * nb * H);
    str.assign(cfg.seqs + 1, cfg.steer0);
    str.back() = {};                                     // the spare sequence
    CU(cudaHostAlloc((void**)&notes, str.size() * NOTE * 4, cudaHostAllocPortable | cudaHostAllocMapped));
    memset(notes, 0, str.size() * NOTE * 4);
    for (Card& k : c) {
        k.use();
        float* w = k.mal<float>(cfg.steer.size());
        Steer* t = k.mal<Steer>(str.size());
        CU(cudaMemcpy(w, cfg.steer.data(), cfg.steer.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(t, str.data(), str.size() * sizeof(Steer), cudaMemcpyHostToDevice));
        k.stp = {t, w, (int)nb, 0, 0, k.hrx ? k.mal<uint4>((size_t)k.rows * NSL * (DOTW + 1), true) : nullptr, k.mal<unsigned>(MAXR, true), notes};
    }
}
bool Engine::steered_at(int seq, int pos) const {
    const Impl& e = *m;
    return e.notes && ((volatile unsigned*)e.notes)[(size_t)seq * NOTE + pos % NOTE] == ((unsigned)pos | NOTE_OPEN);
}
void Engine::steer(int seq, const Steer& s) {
    Impl& e = *m;
    if (e.str.empty()) return;
    const int nb = (int)e.blocks.size();
    MCHECK(seq >= 0 && seq < e.cfg.seqs && !e.last.open, "steering of sequence %d of %d", seq, e.cfg.seqs);
    MCHECK(s.vec < 0 || (s.vec < (int)(e.cfg.steer.size() / (2 * nb * H)) && s.lo >= 0 && s.lo <= s.hi && s.hi < nb && (s.mode == 0 || s.mode == 1) && std::isfinite(s.scale)), "steering: vector %d, mode %d, blocks %d..%d, scale %g", s.vec, s.mode, s.lo, s.hi, s.scale);
    MCHECK(s.gv < 0 || (s.gv < (int)(e.cfg.steer.size() / (2 * nb * H)) && std::isfinite(s.gt) && s.gb >= 0 && s.gb <= s.lo), "steering: gate vector %d above %g", s.gv, s.gt);
    e.alive();
    if (!memcmp(&e.str[seq], &s, sizeof s)) return;
    e.str[seq] = s;
    // in the order of the card's stream: behind the steps and chunks that were issued before, in front of the next. The call returns when the driver has the bytes (pageable memory)
    for (Card& k : e.c) { k.use(); CU(cudaMemcpyAsync((void*)(k.stp.st + seq), &e.str[seq], sizeof(Steer), cudaMemcpyHostToDevice, k.s)); }
}
