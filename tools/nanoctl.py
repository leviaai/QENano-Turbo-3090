#!/usr/bin/env python3
"""Mistral 5 Nano on QEngine: inspect, fixture, bind, validate, serve, rollback, stop, status. Run with the project's .venv, from anywhere."""
import argparse, fcntl, hashlib, json, os, re, signal, subprocess, sys, time, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nanofmt as nf
from nanofmt import Refused

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "run")
STATE = os.path.join(RUN, "state.json")
STOCK_ID = "mistral-5-nano-qengine"


def jload(p):
    with open(p) as f:
        return json.load(f)


def jsave(p, o):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(o, f, indent=1)
    os.replace(p + ".tmp", p)


def fingerprint(base):
    """what identifies the base: config, tokenizer, index and shard headers by hash, shard sizes; contents were hashed after the download (compat/checkpoint.sha256)"""
    fp = {f: nf.sha256(os.path.join(base, f)) for f in ("params.json", "tekken.json", "consolidated.safetensors.index.json")}
    for f in sorted(x for x in os.listdir(base) if x.endswith(".safetensors")):
        p = os.path.join(base, f)
        with open(p, "rb") as h:
            n = int.from_bytes(h.read(8), "little")
            fp[f] = {"bytes": os.path.getsize(p), "header_sha256": hashlib.sha256(h.read(n)).hexdigest()}
    return fp, hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()


def pinned(base):
    """the base must be the pinned revision: its fingerprint is recorded once in compat/base.json, after the shards' own hashes were checked"""
    fp, digest = fingerprint(base)
    p = os.path.join(ROOT, "compat", "base.json")
    if not os.path.isfile(p):
        raise Refused("compat/base.json is missing: run `inspect` on the verified checkpoint first")
    if jload(p)["fingerprint_sha256"] != digest:
        raise Refused(f"the base is not the recorded checkpoint (revision {nf.REVISION})")
    return digest


def geometry(base):
    heads = nf.base_headers(base)
    return heads, nf.modules(jload(os.path.join(base, "params.json")), heads)


def family(m):
    return re.sub(r"^model\.language_model\.layers\.\d+\.", "", m)


def cmd_inspect(a):
    fp, digest = fingerprint(a.base)
    heads, mods = geometry(a.base)
    rows = []
    for m, d in mods.items():
        rows.append({"module": m, "family": family(m), "logical_shape_out_in": [d["out"], d["in"]], "convention": "W[out,in] += alpha/r * B[out,r] @ A[r,in]",
                     "native": [{"weight": n, "rows_of_B": [at, at + k], "row_order": f"trainer [steps={d['steps']},heads={h},d] -> checkpoint [heads,steps,d]" if h else "same",
                                 "dtype": "BF16", "fp8_scales_recomputed": n[:-7] + ".qscale_weight" in heads,
                                 "engine_storage": "INT8 (M5_GDP=int8) or BF16" if len(d["parts"]) > 1 and "w_" not in n or m.endswith("mixer.out_proj") else "FP8" if n[:-7] + ".qscale_weight" in heads else "BF16",
                                 "loader": "load_lora.cpp lora_merge -> load.cuh Engine::Impl::load_card"} for n, at, k, h in d["parts"]]})
    fam = {}
    for r in rows:
        fam.setdefault(r["family"], []).append(int(r["module"].split(".")[3]))
    jsave(os.path.join(ROOT, "compat", "base.json"), {"base": nf.BASE_ID, "revision": nf.REVISION, "fingerprint_sha256": digest, "files": fp})
    jsave(a.out, {"base": nf.BASE_ID, "revision": nf.REVISION, "fingerprint_sha256": digest, "families": fam, "targets": rows,
                  "frozen": ["moe.experts.* (MXFP4, untouched)", "moe.gate", "self_attn.indexer.*", "mixer.conv1d, A_log, dt_bias", "all norms and residual logits", "embed_tokens", "lm_head", "mtp.* (draft head)", "vision_tower, multi_modal_projector"]})
    print(f"{len(rows)} trainer modules -> {sum(len(r['native']) for r in rows)} checkpoint matrices; {a.out}")


def cmd_fixture(a):
    """the same seeded factors in both formats; delta about `rel` of a typical weight (not a trained adapter)"""
    t = jload(a.targets)
    fams, layers = a.families.split(",") if a.families else None, set(map(int, a.layers.split(","))) if a.layers else None
    pick = [r for r in t["targets"] if (not fams or r["family"] in fams) and (not layers or int(r["module"].split(".")[3]) in layers)]
    if not pick:
        raise Refused("no target matches --families / --layers")
    g = np.random.default_rng(a.seed)
    pairs = {}
    for r in pick:
        o, i = r["logical_shape_out_in"]
        A = g.standard_normal((a.rank, i), np.float32) / np.sqrt(i, dtype=np.float32)
        pairs[r["module"]] = (A, g.standard_normal((o, a.rank), np.float32) * np.float32(0 if a.zero else a.rel))
    note = {"synthetic": True, "seed": a.seed, "note": "random factors made by nanoctl fixture; not trained"}
    for fmt in ("nemo-native", "peft"):
        d = a.out if fmt == "nemo-native" else a.out + "-peft"
        os.makedirs(d, exist_ok=True)
        if fmt == "peft":
            nf.save(f"{d}/adapter_model.safetensors", {f"base_model.model.{m}.lora_{x}.weight": v for m, ab in pairs.items() for x, v in zip("AB", ab)})
            jsave(f"{d}/adapter_config.json", {"peft_type": "LORA", "base_model_name_or_path": nf.BASE_ID, "revision": nf.REVISION, "r": a.rank, "lora_alpha": a.alpha, "bias": "none", "target_modules": sorted({family(m) for m in pairs})})
        else:
            nf.save(f"{d}/lora_adapter.safetensors", {f"{m}.lora_{x}": v for m, ab in pairs.items() for x, v in zip("AB", ab)})
            jsave(f"{d}/lora_config.json", {"base_model": nf.BASE_ID, "r": a.rank, "alpha": a.alpha, "target_modules": sorted(pairs)})
        jsave(f"{d}/nano-parent.json", {"base": nf.BASE_ID, "revision": nf.REVISION, "fingerprint_sha256": t["fingerprint_sha256"], **note})
        print(d)


def cmd_bind(a):
    """states which base an adapter was trained on, where its own config does not"""
    if a.revision != nf.REVISION:
        raise Refused(f"only revision {nf.REVISION} is served here")
    jsave(os.path.join(a.adapter, "nano-parent.json"), {"base": nf.BASE_ID, "revision": a.revision, "fingerprint_sha256": pinned(a.base), "stated_by": "nanoctl bind", "evidence": a.evidence})
    print("bound")


def validate(base, adapter):
    """-> report, {native: (A, B, scale)}; raises Refused"""
    digest = pinned(base)
    fmt, cfg, r, alpha, pairs, files = nf.read_adapter(adapter)
    side = os.path.join(adapter, "nano-parent.json")
    par = jload(side) if os.path.isfile(side) else {}
    revs = {x for x in (cfg.get("revision"), cfg.get("base_revision"), par.get("revision")) if x}
    if not revs:
        raise Refused("the adapter does not say which base revision it was trained on; add it with `nanoctl bind`")
    if revs != {nf.REVISION} or par.get("fingerprint_sha256", digest) != digest:
        raise Refused(f"parent revision {sorted(revs)}, this base is {nf.REVISION}")
    heads, mods = geometry(base)
    nat = nf.to_native(pairs, mods, alpha / r)
    hashes = {os.path.basename(f): nf.sha256(f) for f in files}
    ident = hashlib.sha256(json.dumps([digest, hashes], sort_keys=True).encode()).hexdigest()
    host = sum(heads[n]["data_offsets"][1] - heads[n]["data_offsets"][0] for n in nat)
    fams = {}
    for m in pairs:
        fams[family(m)] = fams.get(family(m), 0) + 1
    zero = sum(1 for A, B, s in nat.values() if s == 0 or not A.any() or not B.any())
    return {"result": "pass", "adapter_sha256": ident, "files": hashes, "format": fmt, "parent_revision": nf.REVISION, "base_fingerprint": digest, "rank": r, "alpha": alpha, "scale": alpha / r,
            "synthetic": bool(par.get("synthetic")), "modules": {"supplied": len(pairs), "mapped": len(pairs)}, "native_matrices": len(nat), "zero_delta_matrices": zero, "families": fams, "skipped": [],
            "merged_host_ram_bytes": host, "peak_scratch_bytes": sum(A.nbytes + B.nbytes for A, B, _ in nat.values()) * 2}, nat


def cmd_validate(a):
    try:
        rep, _ = validate(a.base, a.adapter)
    except (Refused, OSError, ValueError, KeyError) as e:
        rep = {"result": "fail", "reason": str(e)}
    if a.report:
        jsave(a.report, rep)
    print(json.dumps(rep, indent=1))
    return rep["result"] != "pass"


# ---- one server at a time

def alive(s):
    """the recorded process, not another one with its number"""
    try:
        with open(f"/proc/{s['pid']}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[19] == s["start"]
    except (OSError, KeyError, TypeError):
        return False


def http(port, path, body=None, timeout=10):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def stop(quiet=False):
    s = jload(STATE) if os.path.isfile(STATE) else {}
    if not alive(s):
        return quiet or print("no server of nanoctl is running")
    os.killpg(s["pid"], signal.SIGTERM)                     # the server lets running replies end
    for _ in range(300):
        if not alive(s):
            break
        time.sleep(.2)
    else:
        os.killpg(s["pid"], signal.SIGKILL)
        time.sleep(2)
    print(f"stopped {s['model']}")


def canary(port, model):
    """one graded answer: exact JSON"""
    r = http(port, "/v1/chat/completions", {"model": model, "temperature": 0, "max_tokens": 1500, "reasoning_effort": "low", "messages": [
        {"role": "user", "content": "Return only a JSON array with the squares of 3, 7 and 12, in this order. No Markdown."}]}, 120)
    c = r["choices"][0]
    try:
        ok = json.loads(c["message"]["content"]) == [9, 49, 144]
    except (TypeError, ValueError):
        ok = False
    return ok, c["finish_reason"]


def launch(base, port, profile, adapter, extra=None):
    prof = jload(os.path.join(ROOT, "profiles", profile + ".json"))
    tree = os.path.join(ROOT, prof["tree"])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("M5_", "QE_"))}   # nothing inherited changes a profile
    env.update(prof["env"], **(extra or {}), QE_DEVICES=prof.get("devices", "0"), QE_STRICT_MODEL="1")
    model, rep = STOCK_ID, None
    if adapter:
        rep, nat = validate(base, adapter)
        if not prof.get("adapters"):
            raise Refused(f"profile {profile} runs without adapters" + (": a finetune needs one card" if "," in prof.get("devices", "0") else ""))
        d = os.path.join(RUN, "compiled", rep["adapter_sha256"][:16])
        os.makedirs(d, exist_ok=True)
        nf.write_native(f"{d}/adapter.safetensors", nat)
        env["M5_ADAPTER"] = f"{d}/adapter.safetensors"
        model = "nano-" + re.sub(r"[^a-z0-9]+", "-", os.path.basename(os.path.abspath(adapter)).lower()).strip("-")[:40] + "-" + rep["adapter_sha256"][:12]
    elif prof["tree"] != "QEngine-stock":
        model = "qenano"
    lib = os.path.join(tree, env.pop("NANO_BUILD", None) or prof.get("build", "build_mistral5"), "libqmistral5.so")
    cpus = env.pop("NANO_CPUS", None) or prof.get("cpus")
    log = os.path.join(ROOT, "logs", f"server-{model}-{profile}.log")
    cmd = ["bash", os.path.join(tree, "server/run.sh"), str(port), "--model", base, "--host", "127.0.0.1", "--max-ctx", str(prof["max_ctx"]), "--served-name", model, "--engine-lib", lib]
    if cpus:
        cmd = ["taskset", "-c", cpus] + cmd                  # this process and its children only
    env["PATH"] = os.path.join(ROOT, ".venv/bin") + ":" + env["PATH"]
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd=ROOT)
    with open(f"/proc/{p.pid}/stat") as f:
        start = f.read().rsplit(")", 1)[1].split()[19]
    st = {"pid": p.pid, "start": start, "port": port, "model": model, "profile": profile, "adapter": adapter and os.path.abspath(adapter), "base": base, "log": log, "extra_env": extra or {},
          "identity": {"adapter_sha256": rep and rep["adapter_sha256"], "base_revision": nf.REVISION, "precision": env.get("M5_GDP", "int8"), "build_sha256": nf.sha256(lib)[:16]}}
    jsave(STATE, st)

    def fail(why):
        stop(True)
        tail = open(log, errors="replace").read().splitlines()[-8:]
        raise Refused(f"{why}\n  " + "\n  ".join(tail))
    while True:
        if p.poll() is not None:
            fail(f"the server ended with status {p.returncode}")
        try:
            http(port, "/health", timeout=3)
            break
        except OSError:
            pass
        if time.time() - t0 > 420:
            fail("not ready after 420 s")
        time.sleep(1)
    ids = [m["id"] for m in http(port, "/v1/models")["data"]]
    if model not in ids:
        fail(f"serves {ids}, not {model}")
    m = re.search(r"mistral5: adapter \S+: (\d+) matrices merged, (\d+) changed", open(log, errors="replace").read())
    if bool(m) != bool(adapter) or (m and (int(m[1]) != rep["native_matrices"] or int(m[2]) == 0 and rep["zero_delta_matrices"] < rep["native_matrices"])):
        fail("the engine did not merge what was validated")
    ready = time.time() - t0
    ok, why = canary(port, model)
    if not ok and not (rep and rep["synthetic"]):           # random factors may spoil an answer; a trained adapter may not
        fail(f"the canary task failed ({why})")
    st.update(ready_s=round(ready, 1), canary=ok, verified=True)
    jsave(STATE, st)
    if ok:
        jsave(os.path.join(RUN, "last-good.json"), st)
    print(json.dumps({k: st[k] for k in ("model", "profile", "port", "pid", "ready_s", "canary", "identity")}, indent=1))


def locked(f):
    def g(a):
        os.makedirs(RUN, exist_ok=True)
        with open(os.path.join(RUN, "gpu0.lock"), "w") as l:
            fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.set_inheritable(l.fileno(), False)
            return f(a)
    return g


@locked
def cmd_serve(a):
    extra = dict(x.split("=", 1) for x in a.env)
    if a.adapter:
        validate(a.base, a.adapter)                          # before the running server is touched
    prev = jload(os.path.join(RUN, "last-good.json")) if os.path.isfile(os.path.join(RUN, "last-good.json")) else None
    stop(True)
    try:
        launch(a.base, a.port, a.profile, a.adapter, extra)
    except Refused as e:
        print(f"FAILED: {e}", file=sys.stderr)
        if prev and not a.no_restore:
            print(f"restoring {prev['model']}", file=sys.stderr)
            launch(prev["base"], prev["port"], prev["profile"], prev["adapter"], prev["extra_env"])
        return 1


@locked
def cmd_rollback(a):
    stop(True)
    launch(a.base, a.port, a.profile, None)


@locked
def cmd_stop(a):
    stop()


def cmd_status(a):
    s = jload(STATE) if os.path.isfile(STATE) else {}
    print(json.dumps({"running": alive(s), **s}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    base = dict(default=os.environ.get("MODEL", "/dev/shm/models/Mistral-5-Nano"))
    def cmd(n, f, *args):
        p = sub.add_parser(n, help=(f.__doc__ or "").split("\n")[0])
        p.set_defaults(f=f)
        for names, kw in args:
            p.add_argument(*names.split(), **kw)
    B, P = ("--base", base), ("--port", dict(type=int, default=18081))
    cmd("inspect", cmd_inspect, B, ("--out", dict(default=os.path.join(ROOT, "compat/targets.json"))))
    cmd("fixture", cmd_fixture, ("--targets", dict(default=os.path.join(ROOT, "compat/targets.json"))), ("--out", dict(required=True)), ("--rank", dict(type=int, default=2)), ("--alpha", dict(type=float, default=4)),
        ("--seed", dict(type=int, default=1)), ("--rel", dict(type=float, default=.05)), ("--families", dict(default="")), ("--layers", dict(default="")), ("--zero", dict(action="store_true")))
    cmd("bind", cmd_bind, B, ("--adapter", dict(required=True)), ("--revision", dict(required=True)), ("--evidence", dict(required=True, help="where the revision is stated")))
    cmd("validate", cmd_validate, B, ("--adapter", dict(required=True)), ("--dry-run", dict(action="store_true", help="validate never starts anything")), ("--report", dict()))
    cmd("serve", cmd_serve, B, P, ("--adapter", dict()), ("--profile", dict(default="interactive")), ("--env", dict(action="append", default=[], metavar="K=V")), ("--no-restore", dict(action="store_true")))
    cmd("rollback", cmd_rollback, B, P, ("--profile", dict(default="stock")))
    cmd("stop", cmd_stop)
    cmd("status", cmd_status)
    a = ap.parse_args()
    try:
        return a.f(a)
    except (Refused, BlockingIOError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
