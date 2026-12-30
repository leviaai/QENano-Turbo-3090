#!/usr/bin/env python3
"""Portable launcher for Mistral 5 Nano on one RTX 3090: looks at what this rental really gives, measures its processor, RAM and PCIe link once (a few seconds), and keeps what a calibration finds.

  portable.py plan      [--mode interactive|batch] [--host-file F]   dry run: allocation, settings, reasons. Loads nothing.
  portable.py up        [--mode ...] [--adapter DIR]                 start with override > calibrated > measured > safe settings; falls back if the start fails.
                                                                     The first start on a machine measures it (tools/lane_probe.cpp); --no-measure leaves that out
  portable.py up        --cards 2                                    on two cards (or --cards 0,2: these ones). Nothing to split: the engine keeps and exchanges experts on the cards by itself
  portable.py measure                                                stop the server and measure the machine again
  portable.py calibrate [--mode ...]                                 stop the server, measure the candidates, save the winner, start it
  portable.py override  --set helpers=8 --set cpus=gpu-socket | --clear

Saved settings hold no CPU or node numbers, only relations ("gpu-socket"); the numbers are worked out again at every start."""
import argparse, hashlib, json, math, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE = os.environ.get("NANO_PORTABLE_DIR", os.path.join(ROOT, "run", "portable"))
ENGINE = os.path.join(ROOT, "profiles", "engine.json")          # {"tree", "build"}: the one engine that is served
GIB = 2 ** 30
MIN_GAIN = 1.1                                                   # processor and link together against the link alone: with less the helpers only cost threads
PINNED_GIB = 46.4                                                # all experts in host RAM (measured, engine log)
SAFE = {"helpers": "off", "cpus": "auto", "spread": "no", "share": "16", "swap": "lru"}
KEYS = {"helpers": "off | auto | a number of threads", "cpus": "auto | all | gpu-socket | gpu-socket-physical", "spread": "no | gpu-socket",
        "share": "1 to 16: of 16 parts of the missing experts, how many the helpers compute (the rest cross the link)", "swap": "lru | value"}


# ---- the machine

class Host:
    """The real machine, or a description of one: {"files": {path: text}, "affinity": [cpus], "nvidia_smi": text, "affinity_control": bool}"""
    def __init__(self, d=None):
        self.d = d

    def read(self, p):
        if self.d is not None:
            return self.d["files"].get(p)
        try:
            with open(p, errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def affinity(self):
        if self.d is not None:
            return set(cpus(self.d["affinity"]))
        try:
            return os.sched_getaffinity(0)
        except (OSError, AttributeError):
            return set(range(os.cpu_count() or 1))

    def can_pin(self):
        if self.d is not None:
            return bool(self.d.get("affinity_control", True))
        try:
            m = os.sched_getaffinity(0)
            os.sched_setaffinity(0, {min(m)})
            os.sched_setaffinity(0, m)
            return True
        except (OSError, AttributeError):
            return False

    def smi(self):
        if self.d is not None:
            return self.d.get("nvidia_smi", "")
        try:
            return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,pci.bus_id,pcie.link.gen.max,pcie.link.width.max,power.limit", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ""


def cpus(s):
    out = []
    for p in (s or "").strip().split(","):
        if p.strip():
            a, _, b = p.strip().partition("-")
            out += range(int(a), int(b or a) + 1)
    return out


def ranges(xs):
    out, xs = [], sorted(xs)
    for x in xs:
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def cgroup_dirs(h):
    """this process's own cgroup and those above it, nearest first; a container usually sees its own as the root"""
    rel = next((l.split("::", 1)[1] for l in (h.read("/proc/self/cgroup") or "").splitlines() if "::" in l), "/").strip("/")
    out = []
    while rel:
        out.append("/sys/fs/cgroup/" + rel)
        rel = rel.rpartition("/")[0]
    return out + ["/sys/fs/cgroup"]


def detect(h):
    notes, hw = [], {}
    info = h.read("/proc/cpuinfo") or ""
    flags = set((re.search(r"^flags\s*:\s*(.*)$", info, re.M) or [0, ""])[1].split())
    a512 = {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512_vnni", "avx512vbmi"} <= flags
    hw["cpu"] = {"model": (re.search(r"^model name\s*:\s*(.*)$", info, re.M) or [0, "unknown"])[1].strip(), "host_logical": len(re.findall(r"^processor\s*:", info, re.M)),
                 "avx2": {"avx2", "fma"} <= flags, "avx512": a512, "form": "AVX-512" if a512 else "AVX2" if {"avx2", "fma"} <= flags else "scalar"}
    allowed, dirs = h.affinity(), cgroup_dirs(h)
    for d in dirs:                                           # the kernel applies the cpuset to the affinity; a container without one does not say so
        t = h.read(d + "/cpuset.cpus.effective")
        if t and t.strip():
            allowed &= set(cpus(t)) or allowed
            break
    quota = None
    for d in dirs:
        t = (h.read(d + "/cpu.max") or "").split()
        if len(t) == 2 and t[0] != "max":
            quota = min(quota or 1e9, int(t[0]) / int(t[1]))
    q, p = h.read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), h.read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota is None and q and p and int(q) > 0:
        quota = int(q) / int(p)
    sib = {}
    for c in allowed:
        t = h.read(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        sib[c] = min(cpus(t)) if t else None
    if None in sib.values():
        notes.append("SMT siblings are not visible: physical cores are unknown")
    phys = None if None in sib.values() else len(set(sib.values()))
    pkg = {c: (h.read(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id") or "").strip() for c in allowed}
    nodes = {}
    mems = next((h.read(d + "/cpuset.mems.effective") for d in dirs if (h.read(d + "/cpuset.mems.effective") or "").strip()), None)
    if mems is None:
        mems = (re.search(r"Mems_allowed_list:\s*(\S+)", h.read("/proc/self/status") or "") or [0, None])[1]
    for n in cpus(h.read("/sys/devices/system/node/online")):
        if mems and n not in cpus(mems):
            continue
        free = re.search(r"MemFree:\s*(\d+)", h.read(f"/sys/devices/system/node/node{n}/meminfo") or "")
        nodes[n] = {"allowed_cpus": sorted(set(cpus(h.read(f"/sys/devices/system/node/node{n}/cpulist"))) & allowed), "free_gib": round(int(free[1]) / 2 ** 20, 1) if free else None}
    if not nodes:
        notes.append("NUMA layout is not visible: treated as one node")
    hw["alloc"] = {"allowed_logical": len(allowed), "allowed_physical": phys, "quota_cpus": quota and round(quota, 2), "effective_cpus": max(1, min(len(allowed), math.ceil(quota) if quota else 1 << 20)), "can_pin": h.can_pin()}
    if not hw["alloc"]["can_pin"]:
        notes.append("CPU affinity control is denied: no pinning, no spreading")
    mi = {k: int(v) * 1024 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", h.read("/proc/meminfo") or "", re.M)}
    lim = [int(t) for d in dirs for t in [(h.read(d + "/memory.max") or "").strip()] if t.isdigit()]
    v1 = (h.read("/sys/fs/cgroup/memory/memory.limit_in_bytes") or "").strip()
    if v1.isdigit() and int(v1) < 1 << 60:
        lim.append(int(v1))
    total, avail = mi.get("MemTotal", 0), mi.get("MemAvailable", 0)
    if lim:
        d = next((d for d in dirs if h.read(d + "/memory.current")), None)
        st = dict(re.findall(r"^(\w+) (\d+)$", h.read(d + "/memory.stat") or "", re.M)) if d else {}
        used = int(h.read(d + "/memory.current")) - int(st.get("inactive_file", 0)) if d else 0     # (files in /dev/shm count as used: they cannot be dropped)
        avail = min(avail or 1 << 60, min(lim) - used)
    hw["memory"] = {"host_gib": round(total / GIB, 1), "limit_gib": round(min(lim) / GIB, 1) if lim else None, "available_gib": round(avail / GIB, 1)}
    g = [x.strip() for x in (h.smi().strip().splitlines() or [""])[0].split(",")]
    hw["gpu"], gnode = None, None
    if len(g) >= 5:
        bus = g[4].lower()
        bus = bus[4:] if len(bus.split(":")[0]) == 8 else bus
        t = (h.read(f"/sys/bus/pci/devices/{bus}/numa_node") or "").strip()
        gnode = int(t) if re.fullmatch(r"\d+", t) else None
        if gnode is None and len(nodes) == 1:
            gnode = min(nodes)
        num = lambda x: float(x) if re.fullmatch(r"[\d.]+", x) else None
        hw["gpu"] = {"name": g[0], "vram_mib": num(g[1]), "free_mib": num(g[2]), "driver": g[3], "pcie": f"gen{g[5]} x{g[6]}" if len(g) > 6 else None, "power_w": num(g[7]) if len(g) > 7 else None, "node": gnode}
        if gnode is None:
            notes.append("the GPU's NUMA node is not visible: no choice of socket")
        if len(h.smi().strip().splitlines()) > 1:
            notes.append("more than one GPU is visible: only device 0 is used, unless up gets --cards 2")
    here = set(nodes.get(gnode, {}).get("allowed_cpus", []))
    sockets = {pkg[c] for c in here} - {""}
    near = sorted(c for c in allowed if pkg[c] in sockets) if sockets else []
    hw["_near"] = near
    hw["_near_physical"] = sorted({min(c for c in near if sib[c] == s) for s in {sib[c] for c in near}}) if near and phys else []
    hw["_allowed"] = sorted(allowed)
    hw["numa"] = {"nodes": len(nodes) or 1, "sockets": len(set(pkg.values()) - {""}) or 1, "near_nodes": sum(bool(set(n["allowed_cpus"]) & set(near)) for n in nodes.values()), "near_cpus": len(near), "layout": nodes}
    hw["_near_nodes"] = sorted((n for n, x in nodes.items() if set(x["allowed_cpus"]) & set(near)), key=lambda n: (n != gnode, n))
    hw["notes"] = notes
    return hw


# ---- what to run

def engine():
    try:
        with open(ENGINE) as f:
            e = json.load(f)
    except OSError:
        return {"tree": ".", "build": "build_mistral5", "split": True, "sha": "not built"}
    so = os.path.join(ROOT, e["tree"], e["build"], "libqmistral5.so")
    if os.path.isfile(so):
        with open(so, "rb") as f:
            e["sha"] = hashlib.file_digest(f, "sha256").hexdigest()[:16]
    return {"sha": "not built", **e}


def key(hw, eng, model="8b1fcd46|int8|ctx262144"):
    g, a = hw["gpu"] or {}, hw["alloc"]
    mem = hw["memory"]["limit_gib"] or hw["memory"]["host_gib"]
    what = {"gpu": g.get("name"), "vram": g.get("vram_mib"), "pcie": g.get("pcie"), "power": g.get("power_w"), "driver": (g.get("driver") or "").split(".")[0], "cpu": hw["cpu"]["model"], "form": hw["cpu"]["form"],
            "cpus": a["effective_cpus"], "allowed": a["allowed_logical"], "physical": a["allowed_physical"], "pin": a["can_pin"], "mem16": round(mem / 16), "nodes": hw["numa"]["nodes"], "near": [hw["numa"]["near_nodes"], hw["numa"]["near_cpus"]],
            "engine": eng["sha"], "model": model}
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16], what


def workers_to_try(hw):
    """numbers of helper threads that the probe measures: never more than half of what may be used, the rest drives the card and writes the replies"""
    most = min(24, hw["alloc"]["effective_cpus"] // 2)
    return sorted({w for w in (4, 8, 12, 16, 24) if w <= most} | ({most} if most >= 4 else set()))


def split(m):
    """what a measurement (tools/lane_probe.cpp: experts a second) says: -> helpers, share, reason. Pure, so that the tests can drive it.
    The processor and the link work on the missing experts at the same time, so both are done together if each gets its part of the sum of what they do WHILE THE OTHER ONE WORKS: they share the RAM."""
    rs = [r for r in m["runs"] if r["lane"] > 0 and r["link"] > 0]
    if not rs or not m["link_alone"] > 0:
        return "off", "16", "helpers off: the measurement gave no speed of the processor or of the link"
    most = max(r["lane"] + r["link"] for r in rs)
    b = min((r for r in rs if r["lane"] + r["link"] >= .95 * most), key=lambda r: r["workers"])       # the fewest threads that do as well
    gb = m["expert_mb"] / 1e3
    said = f"measured: {b['workers']} helpers compute {b['lane'] * gb:.0f} GB/s of experts while the link carries {b['link'] * gb:.0f} GB/s ({m['link_alone'] * gb:.0f} alone)"
    if b["lane"] + b["link"] < MIN_GAIN * m["link_alone"]:
        return "off", "16", f"helpers off: {said}: together hardly more than the link alone"
    return str(b["workers"]), str(max(1, min(15, round(16 * b["lane"] / (b["lane"] + b["link"]))))), said


def safe(hw, eng=None, m=None):
    """settings before a calibration, and why. m: what the probe measured here, {mode: measurement}[mode]; None: nothing"""
    s, why = dict(SAFE), []
    c, a, n = hw["cpu"], hw["alloc"], hw["numa"]
    limited = a["quota_cpus"] and a["quota_cpus"] < .9 * a["allowed_logical"]
    if c["avx512"] and n["nodes"] == 1 and a["effective_cpus"] >= 16 and not limited:
        s["helpers"] = "auto"
        why.append("helpers auto: AVX-512, one memory node, 16 or more CPUs without a quota; upstream measured a gain there (not verified by us)")
    else:
        r = "no AVX2" if not c["avx2"] else "a CPU quota" if limited else f"{n['nodes']} memory nodes" if n["nodes"] > 1 else "AVX2 only" if not c["avx512"] else "few CPUs"
        why.append(f"helpers off: {r}; off was faster on our shared EPYC, and it cannot starve the threads that drive the GPU")
    if not a["can_pin"]:
        s["cpus"] = "all"
        why.append("no pinning: affinity control is denied")
    elif n["sockets"] > 1 and n["near_cpus"] >= 8:
        s["cpus"] = "gpu-socket"
        why.append(f"CPUs of the GPU's socket only ({n['near_cpus']} of {a['allowed_logical']} allowed)")
    else:
        s["cpus"] = "all"
        why.append("all allowed CPUs: " + ("one socket" if n["sockets"] == 1 else "the GPU's socket is unknown or gives fewer than 8 CPUs"))
    if (eng or {}).get("split"):
        s["swap"] = "value"
        why.append("exchange of experts by value: fewer transfers on every recorded trace, and it costs the CPU next to nothing")
        server = c["avx2"] and a["effective_cpus"] >= 32 and n["near_nodes"] > 1      # several memory nodes on the GPU's socket: the EPYC that our numbers are from, and its like
        if m:
            s["helpers"], s["share"], why[0] = split(m)
        elif server:
            s["helpers"], s["share"] = "16", "11"
            why[0] = "16 helpers compute 11 of 16 missing experts, the link carries the rest: the measured winner on our EPYC 7642, which has several memory nodes a socket as this machine has (not measured here)"
        if server and s["helpers"] != "off":
            if a["can_pin"]:
                s["spread"] = "gpu-socket"
                why.append(f"experts spread over the {n['near_nodes']} memory nodes of the GPU's socket, for the helpers' memory bandwidth")
                return s, why
    why.append("experts on the GPU's memory node (upstream's default); spreading is only used when calibration shows a gain")
    return s, why


def warnings(hw):
    w, g, m = [], hw["gpu"], hw["memory"]["available_gib"]
    if not g:
        w.append("STOP: no NVIDIA GPU is visible")
    else:
        if "3090" not in g["name"] or "Ti" in g["name"]:
            w.append(f"{g['name']}: only the RTX 3090 24 GB was tested")
        if (g["free_mib"] or 0) < 22500:
            w.append(f"only {g['free_mib']:.0f} MiB of VRAM is free (another process, or our own server is running)")
        if g["pcie"] and g["pcie"] != "gen4 x16":
            w.append(f"PCIe {g['pcie']}: the link is the main limit of this model; expect less than on gen4 x16")
    if m < PINNED_GIB + 12:
        w.append(f"{m:.0f} GiB of RAM available, about {PINNED_GIB + 12:.0f} wanted with every expert in RAM: the engine keeps fewer copies and is slower (our own running server also counts as used)")
    if not hw["cpu"]["avx2"]:
        w.append("no AVX2: the GPU does all the work")
    return w


def resolve(s, hw, eng):
    """-> (CPU set or None, environment). Anything this host cannot do is left out."""
    mask = {"gpu-socket": hw["_near"], "gpu-socket-physical": hw["_near_physical"] or hw["_near"]}.get(s["cpus"]) if hw["alloc"]["can_pin"] else None
    env, h = {}, str(s["helpers"])
    if h == "off":
        env["M5_LANE_STEP"] = "0"
    elif h != "auto":
        env["M5_LANE_STEP"], env["M5_LANE_WORKERS"] = "1", str(max(1, min(int(h), 32 if eng.get("split") else 16, max(1, hw["alloc"]["effective_cpus"] // 2))))
    if eng.get("split"):                                     # an engine without these switches must not be told that it has them
        if h != "off" and str(s.get("share", "16")) != "16":
            env["M5_LANE_SHARE"] = str(s["share"])
        if s.get("swap") == "value":
            env["M5_SWAP_VALUE"] = "1"
    if s["spread"] == "gpu-socket" and hw["alloc"]["can_pin"] and len(hw["_near_nodes"]) > 1:
        env["M5_HOME_ANY"], env["M5_HOME_NODES"] = "1", ",".join(map(str, hw["_near_nodes"]))
    return set(mask) if mask else None, env


def candidates(hw, first, eng=None):
    """a small list: the start settings, then one change each; for an engine that splits the missing experts, the split at a few shares"""
    out, a, n = [first], hw["alloc"], hw["numa"]
    half = min(16, a["effective_cpus"] // 2)
    def add(**k):
        s = {**first, **k}
        if s not in out:
            out.append(s)
    if n["near_nodes"] > 1 and a["can_pin"]:
        add(spread="gpu-socket")
    if hw["cpu"]["avx2"] and half >= 4:
        add(helpers="off")
        for w in sorted({w for w in (8, 16) if w <= half} or {half}, reverse=True):
            add(helpers=str(w))
        if n["near_nodes"] > 1 and a["can_pin"]:
            add(helpers=str(half), spread="gpu-socket")
    if (eng or {}).get("split"):
        near = {"spread": "gpu-socket"} if n["near_nodes"] > 1 and a["can_pin"] else {}
        out = [first]
        add(helpers="off", share="16", **near)
        if hw["cpu"]["avx2"] and a["effective_cpus"] >= 8:
            many = min(24, a["effective_cpus"] // 2)
            for w, sh in [(min(many, 16), "16"), (min(many, 16), "13"), (min(many, 16), "8"), (many, "11") if many > 16 else (max(2, many // 2), "8")]:
                add(helpers=str(w), share=sh, **near)
    return out


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def store(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(o, f, indent=1)
    os.replace(p + ".tmp", p)


def check(s):
    for k, v in s.items():
        if k == "share" and re.fullmatch(r"[1-9]|1[0-6]", str(v)):
            continue
        if k not in KEYS or not (v in KEYS[k].replace("a number of threads", "").split(" | ") or k == "helpers" and re.fullmatch(r"[1-9]\d?", str(v))):
            raise SystemExit(f"{k}={v}: known settings are {KEYS}")
    return s


def choose(hw, eng, mode):
    """-> settings, source, reasons"""
    first, why = safe(hw, eng)
    k, _ = key(hw, eng)
    o = load(f"{STORE}/override.json")
    if o and o.get(mode):
        return {**first, **check(o[mode])}, "manual override", ["set by hand; `override --clear` removes it"]
    c = load(f"{STORE}/{k}.json") or {}
    if c.get(mode, {}).get("accepted"):
        return c[mode]["settings"], "calibrated on this allocation " + c[mode]["date"], [c[mode]["reason"]]
    if measured(c, mode):
        s, why = safe(hw, eng, measured(c, mode))
        return s, "measured on this allocation " + c["probe"]["date"], why
    others = [f for f in os.listdir(STORE) if re.fullmatch(r"[0-9a-f]{16}\.json", f)] if os.path.isdir(STORE) else []
    return first, "safe defaults (not calibrated here)", why + (["a saved calibration exists for another allocation, engine or model: not used"] if others else [])


# ---- the measurement of the first start

def measured(c, mode):
    m = ((c or {}).get("probe") or {}).get(mode)
    return m if m and "runs" in m else None


def wants_probe(hw, eng, mode):
    """nothing better is known, and the engine can split the missing experts"""
    if not (eng.get("split") and hw["gpu"] and hw["cpu"]["avx2"] and workers_to_try(hw)):
        return False
    if (load(f"{STORE}/override.json") or {}).get(mode):
        return False
    c = load(f"{STORE}/{key(hw, eng)[0]}.json") or {}
    return "probe" not in c and not c.get(mode, {}).get("accepted")


def probe_program(eng):
    """builds tools/lane_probe.cpp with the engine's own files (3 s), again when one of them has changed. -> path, or None and why"""
    src = os.path.join(ROOT, eng["tree"], "src/models/mistral5")
    files = [os.path.join(ROOT, "tools/lane_probe.cpp"), os.path.join(src, "moe_lane.cpp"), os.path.join(src, "moe_lane_step.cpp")]
    h = hashlib.sha256()
    for f in files + [os.path.join(src, x) for x in ("moe_lane.h", "moe_lane_step.h")]:
        try:
            with open(f, "rb") as g:
                h.update(g.read())
        except OSError as e:
            return None, str(e)
    exe = os.path.join(STORE, "lane_probe-" + h.hexdigest()[:12])
    if not os.path.isfile(exe):
        os.makedirs(STORE, exist_ok=True)
        try:
            p = subprocess.run([os.environ.get("CXX", "g++"), "-O2", "-std=c++20", "-ffp-contract=off", "-I" + src, *files, "-lpthread", "-ldl", "-o", exe + ".tmp"], capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, str(e)
        if p.returncode:
            return None, p.stderr.strip()[-300:]
        os.replace(exe + ".tmp", exe)
    return exe, ""


def probe(hw, eng):
    """measures this machine with nothing of ours on it and saves the result, also a failure: a start does not try again. The server has to be stopped"""
    exe, err = probe_program(eng)
    out = {"date": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    mask = resolve({**safe(hw)[0], "helpers": "off"}, hw, eng)[0]                          # the CPUs that the server will get
    todo = [("interactive", 4), ("batch", 16)]                                              # missing experts of a layer at once, about
    while todo and not err:
        mode, uses = todo.pop(0)
        try:
            p = subprocess.run([exe, ",".join(map(str, workers_to_try(hw))), str(uses)], capture_output=True, text=True, timeout=90, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
                               preexec_fn=(lambda: os.sched_setaffinity(0, mask)) if mask else None)
            r = json.loads(p.stdout)
            err = r.get("error") or r.get("link_error") or ""
            again = mode in out
            if not again or r["link_alone"] > out[mode]["link_alone"]:
                out[mode] = r
            if not (todo or again or err):                   # the link is the same for both: a clearly slower one had other work beside it (shared hosts), so it is measured once more
                low, high = sorted(("interactive", "batch"), key=lambda x: out[x]["link_alone"])
                if out[low]["link_alone"] < .9 * out[high]["link_alone"]:
                    todo.append((low, {"interactive": 4, "batch": 16}[low]))
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            err = f"{type(e).__name__}: {e}"
    if err:
        out = {"date": out["date"], "error": err}
        print(f"measuring this machine failed ({err}): going on with safe settings", file=sys.stderr)
    k, what = key(hw, eng)
    c = load(f"{STORE}/{k}.json") or {"key": what}
    c["probe"] = out
    store(f"{STORE}/{k}.json", c)
    return out


# ---- running it

def nanoctl(*a, mask=None, timeout=600):
    was = None
    if mask:
        try:
            was = os.sched_getaffinity(0)
            os.sched_setaffinity(0, mask)                    # the server inherits it
        except OSError as e:
            print(f"pinning failed ({e}): going on without", file=sys.stderr)
            was = None
    try:
        return subprocess.run([sys.executable, os.path.join(ROOT, "tools/nanoctl.py"), *a], capture_output=True, text=True, timeout=timeout)
    finally:
        if was:
            os.sched_setaffinity(0, was)


def start(s, hw, eng, mode, adapter=None, extra=()):
    mask, env = resolve(s, hw, eng)
    store(os.path.join(ROOT, "profiles", f"auto-{mode}.json"), {"generated_by": "portable.py, made again at every start", "tree": eng["tree"], "build": eng["build"], "adapters": True, "max_ctx": 262144, "env": {"QE_READ_AHEAD": "0", **env}})   # (read-ahead would keep prompt tokens on disk)
    a = ["serve", "--profile", f"auto-{mode}", "--no-restore"] + (["--adapter", adapter] if adapter else [])
    for x in extra:
        a += ["--env", x]
    p = nanoctl(*a, mask=mask)
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def up(s, hw, eng, mode, adapter=None, extra=()):
    for name, t in (("chosen", s), ("safe defaults", safe(hw, eng)[0]), ("plain engine", {**SAFE, "cpus": "all"})):
        ok, out = start(t, hw, eng, mode, adapter, extra)
        if ok:
            print(f"serving with {name}: {t}\n{out}")
            return 0
        print(f"{name} {t}: start failed\n{out[-900:]}", file=sys.stderr)
    return 1


def pick_cards(text, seen):
    """--cards: "2" (the first two) or "0,2" (the numbers that nvidia-smi shows). seen: [(number, name, MiB free)]. -> "0,2" """
    if not re.fullmatch(r"\d+(,\d+)*", text or ""):
        raise SystemExit(f"--cards {text}: a number of cards (2) or their numbers in nvidia-smi (0,2)")
    have = [str(n) for n, _, _ in seen]
    ids = text.split(",") if "," in text else have[:int(text)] if 0 < int(text) <= len(have) else None
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(have):
        raise SystemExit(f"--cards {text}: this machine shows {len(have)} card(s): {', '.join(have) or 'none'}")
    if len(ids) > 2:
        raise SystemExit("--cards: one or two cards. The engine can use up to four, but only one and two were tested here")
    return ",".join(ids)


def cards_seen():
    try:
        t = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [(int(a), b, float(c)) for a, b, c in (([x.strip() for x in l.split(",")] for l in t.splitlines() if l.count(",") == 2))]


def up_cards(ids, eng, mode, adapter=None, extra=()):
    """several cards: the engine's own settings. The split between processor and link is for one card only"""
    if adapter:
        raise SystemExit("a finetune needs one card: leave --cards out, or start without the finetune")
    name = f"auto-{mode}-cards"
    store(os.path.join(ROOT, "profiles", name + ".json"), {"generated_by": "portable.py, made again at every start", "tree": eng["tree"], "build": eng["build"], "adapters": False, "max_ctx": 262144, "devices": ids, "env": {"QE_READ_AHEAD": "0"}})
    p = nanoctl("serve", "--profile", name, "--no-restore", *(y for x in extra for y in ("--env", x)))
    out = (p.stdout + p.stderr).strip()
    print(f"serving on cards {ids}\n{out}" if p.returncode == 0 else f"the start on cards {ids} failed\n{out[-900:]}", file=sys.stdout if p.returncode == 0 else sys.stderr)
    return p.returncode


def measure(label, level, tokens=300):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "bench/scale.py"), "18081", label, str(level), str(tokens), "1"], capture_output=True, text=True, timeout=400)
    r = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    return r[-1] if r and "error" not in r[-1] else None


def decide(runs, first):
    """runs: [(settings, tok/s)] with the first settings measured at least twice. -> winner, accepted, reason. Pure, so that the tests can drive it."""
    by = {}
    for s, v in runs:
        by.setdefault(json.dumps(s, sort_keys=True), []).append(v)
    base = by[json.dumps(first, sort_keys=True)]
    noise = (max(base) - min(base)) / max(base)
    if noise > .10:
        return first, False, f"the start settings themselves varied by {noise:.0%} between runs (a busy host?): nothing saved"
    mean = {k: sum(v) / len(v) for k, v in by.items()}
    best = max(mean, key=mean.get)
    b0 = mean[json.dumps(first, sort_keys=True)]
    gain = mean[best] / b0 - 1
    if json.loads(best) == first or gain < max(.03, noise):
        return first, True, f"no candidate beat the start settings by more than {max(.03, noise):.0%} (noise {noise:.1%}): the simpler settings stay"
    if len(by[best]) < 2 or min(by[best]) <= max(base):
        return first, True, f"the best candidate (+{gain:.0%}) was not ahead in every run: the start settings stay"
    return json.loads(best), True, f"+{gain:.0%} over the start settings, ahead in every run (noise {noise:.1%})"


def calibrate(hw, eng, mode):
    if wants_probe(hw, eng, mode):
        nanoctl("stop")
        probe(hw, eng)
    first, _ = safe(hw, eng, measured(load(f"{STORE}/{key(hw, eng)[0]}.json"), mode))
    cand, level = candidates(hw, first, eng), 1 if mode == "interactive" else 16
    g = hw["gpu"]
    if not g:
        raise SystemExit("no GPU")
    runs, raw = [], []

    def go(s, n):
        ok, out = start(s, hw, eng, mode)
        if not ok:
            print(f"{s}: start failed, left out: {out[-200:]}")
            return
        if mode == "interactive":                            # the first reply after a start also fills the card with its experts: 7 to 25% slower, not a busy host
            measure(f"warmup-{mode}", level, 600)
        for _ in range(n):
            r = measure(f"calibrate-{mode}", level, 600 if mode == "interactive" else 300)
            if r:
                runs.append((s, r["e2e_tps"]))
                raw.append({"settings": s, **r})
                print(f"{s}: {r['e2e_tps']} tok/s, first token {r['ttft_max']} s", flush=True)
    n = 3 if mode == "interactive" else 1
    go(first, n)
    if not runs:
        print("the start settings gave no measurement", file=sys.stderr)
        return up(first, hw, eng, mode)
    for s in cand[1:]:
        go(s, n)
    best = max((r for r in runs if r[0] != first), key=lambda r: r[1], default=None)
    if best and best[1] > runs[0][1] * 1.02:                 # the finalist once more, the start settings behind it
        go(best[0], n)
    go(first, n)
    win, accepted, why = decide(runs, first)
    k, what = key(hw, eng)
    f = f"{STORE}/{k}.json"
    c = load(f) or {"key": what}
    c[mode] = {"settings": win, "accepted": accepted, "reason": why, "fallback": first, "date": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "agents": level, "raw": raw}
    if accepted or not c.get(mode, {}).get("accepted"):
        store(f, c)
    print(f"{why}\nwinner: {win}\nsaved: {f if accepted else 'as not accepted, will not be used'}")
    return up(win, hw, eng, mode)


def show(hw, eng, mode):
    s, src, why = choose(hw, eng, mode)
    mask, env = resolve(s, hw, eng)
    pub = {k: v for k, v in hw.items() if not k.startswith("_")}
    print(json.dumps({"detected": pub, "engine": eng, "profile_key": key(hw, eng)[0], "mode": mode, "settings": s, "source": src, "reasons": why,
                      "at_start": {"cpus": ranges(mask) if mask else "all allowed", "environment": env}, "measures_first": wants_probe(hw, eng, mode), "calibration_would_try": candidates(hw, safe(hw, eng, measured(load(f"{STORE}/{key(hw, eng)[0]}.json"), mode))[0], eng), "warnings": warnings(hw)}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "up", "measure", "calibrate", "override"])
    ap.add_argument("--mode", choices=["interactive", "batch"], default="interactive")
    ap.add_argument("--adapter")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="up: a switch of the engine or the server")
    ap.add_argument("--host-file", help="plan only: a described machine instead of this one")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=str(KEYS))
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--no-measure", action="store_true", help="up: do not measure the machine at its first start")
    ap.add_argument("--cards", metavar="2|0,1", help="up: how many cards, or which ones (default: the first one only)")
    a = ap.parse_args()
    if a.cmd == "override":
        o = load(f"{STORE}/override.json") or {}
        o[a.mode] = None if a.clear else check({**(o.get(a.mode) or {}), **dict(x.split("=", 1) for x in a.set)})
        store(f"{STORE}/override.json", o)
        return print(json.dumps(o))
    if a.host_file and a.cmd != "plan":
        raise SystemExit("--host-file is for plan only")
    hw, eng = detect(Host(load(a.host_file)) if a.host_file else Host()), engine()
    if a.cmd == "plan":
        return show(hw, eng, a.mode)
    ids = pick_cards(a.cards, cards_seen()) if a.cards and a.cmd == "up" else "0"
    if a.cards and a.cmd != "up":
        raise SystemExit("--cards is for up only: measure and calibrate look at one card")
    if "," not in ids and ids != "0":
        raise SystemExit(f"--cards {ids}: one card is always card 0")
    for w in warnings(hw):
        print("warning:", w, file=sys.stderr)
    if not hw["gpu"]:
        return 1
    if "," in ids:
        nanoctl("stop")                                      # the free memory below must not count our own server
        for n, name, free in cards_seen():
            if str(n) in ids.split(",") and (free < 22500 or "3090" not in name):
                print(f"warning: card {n} ({name}): {free:.0f} MiB free; only RTX 3090 24 GB cards with nothing else on them were tested", file=sys.stderr)
        return up_cards(ids, eng, a.mode, a.adapter, a.env)
    if a.cmd == "calibrate":
        return calibrate(hw, eng, a.mode)
    if a.cmd == "measure" or (not a.no_measure and wants_probe(hw, eng, a.mode)):
        print("measuring this machine: processor, RAM and PCIe link (once, some seconds)", flush=True)
        nanoctl("stop")                                      # our own server would be measured, too, and it is started again anyway
        o = probe(hw, eng)
        if a.cmd == "measure":
            for x in ("interactive", "batch"):
                print(f"{x}: {split(o[x])}" if x in o else f"{x}: not measured")
            return "error" in o
    return up(choose(hw, eng, a.mode)[0], hw, eng, a.mode, a.adapter, a.env)


if __name__ == "__main__":
    sys.exit(main())
