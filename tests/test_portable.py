"""Selection logic on described machines. SIMULATED hardware: this checks parsing and decisions, not speed on such machines."""
import json, os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import portable as P

A2 = "fpu sse2 avx avx2 fma"
A5 = A2 + " avx512f avx512bw avx512vl avx512dq avx512_vnni avx512vbmi"
ENG = {"tree": "t", "build": "b", "sha": "e" * 16}


def host(model, flags, nodes, smt=True, sockets=1, quota=None, mem=128, limit=None, affinity=None, pin=True, gpu_node=0, hide=(), gpu="NVIDIA GeForce RTX 3090", v1=False, used=2):
    """nodes: physical cores of each node; SMT siblings are numbered behind all cores, as on EPYC"""
    P_ = sum(nodes); f = {}; at = 0; n_cpu = P_ * (2 if smt else 1)
    f["/proc/cpuinfo"] = "".join(f"processor\t: {i}\nmodel name\t: {model}\nflags\t\t: {flags}\n\n" for i in range(n_cpu))
    f["/proc/meminfo"] = f"MemTotal:       {mem << 20} kB\nMemAvailable:   {(mem - 6) << 20} kB\n"
    f["/proc/self/cgroup"] = "0::/\n"
    f["/sys/devices/system/node/online"] = f"0-{len(nodes) - 1}\n"
    for n, k in enumerate(nodes):
        ids = list(range(at, at + k)) + (list(range(P_ + at, P_ + at + k)) if smt else [])
        f[f"/sys/devices/system/node/node{n}/cpulist"] = P.ranges(ids) + "\n"
        f[f"/sys/devices/system/node/node{n}/meminfo"] = f"Node {n} MemFree:  {(mem // len(nodes)) << 20} kB\n"
        for c in ids:
            core = c % P_
            f[f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"] = f"{core},{core + P_}\n" if smt else f"{core}\n"
            f[f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id"] = f"{n * sockets // len(nodes)}\n"
        at += k
    if quota and not v1:
        f["/sys/fs/cgroup/cpu.max"] = f"{int(quota * 100000)} 100000\n"
    if quota and v1:
        f["/sys/fs/cgroup/cpu/cpu.cfs_quota_us"], f["/sys/fs/cgroup/cpu/cpu.cfs_period_us"] = str(int(quota * 100000)), "100000"
    if limit:
        f["/sys/fs/cgroup/memory.max"], f["/sys/fs/cgroup/memory.current"] = str(limit << 30), str(used << 30)
    f["/sys/bus/pci/devices/0000:41:00.0/numa_node"] = f"{gpu_node}\n"
    f = {k: v for k, v in f.items() if not any(h in k for h in hide)}
    return {"files": f, "affinity": affinity or f"0-{n_cpu - 1}", "affinity_control": pin, "nvidia_smi": f"{gpu}, 24576, 24200, 595.99.02, 00000000:41:00.0, 4, 16, 350.00\n"}


HOSTS = {
    "small-avx2": host("AMD Ryzen 7 3700X 8-Core Processor", A2, [8], mem=64),
    "shared-epyc": host("AMD EPYC 7642 48-Core Processor", A2, [12] * 8, sockets=2, quota=46.08, mem=2000, limit=241, gpu_node=3),
    "desktop-avx512": host("AMD Ryzen 9 9950X 16-Core Processor", A5, [16], mem=128),
    "desktop-avx2": host("AMD Ryzen 9 5950X 16-Core Processor", A2, [16], mem=128),
    "quota-limited": host("Intel(R) Xeon(R) Gold 6338", A5, [32, 32], sockets=2, quota=8, mem=512, limit=96, gpu_node=1),
    "no-numa-control": host("AMD EPYC 7742 64-Core Processor", A2, [64, 64], sockets=2, mem=1000, limit=128, pin=False, hide=("/node/", "numa_node", "topology")),
}


def see(name):
    return P.detect(P.Host(HOSTS[name]))


def test_fixture_files_are_current():
    d = os.path.join(P.ROOT, "fixtures/hosts")
    os.makedirs(d, exist_ok=True)
    for n, h in HOSTS.items():
        json.dump(h, open(f"{d}/{n}.json", "w"))
        assert P.detect(P.Host(P.load(f"{d}/{n}.json"))) == see(n)


def test_small_avx2():
    hw = see("small-avx2"); s, _ = P.safe(hw)
    assert hw["cpu"]["form"] == "AVX2" and hw["alloc"]["effective_cpus"] == 16 and hw["alloc"]["allowed_physical"] == 8
    assert s == {**P.SAFE, "cpus": "all"}
    assert P.resolve(s, hw, ENG) == (None, {"M5_LANE_STEP": "0"})
    assert any("RAM" in w for w in P.warnings(hw)) and max(int(c["helpers"]) for c in P.candidates(hw, s) if c["helpers"].isdigit()) == 8


def test_shared_epyc_matches_the_verified_setup():
    hw = see("shared-epyc"); s, _ = P.safe(hw); mask, env = P.resolve(s, hw, ENG)
    assert hw["alloc"]["quota_cpus"] == 46.08 and hw["alloc"]["effective_cpus"] == 47 and hw["alloc"]["allowed_logical"] == 192
    assert hw["memory"]["limit_gib"] == 241 and hw["memory"]["host_gib"] == 2000
    assert P.ranges(mask) == "0-47,96-143" and env == {"M5_LANE_STEP": "0"}             # tuned-v1, worked out instead of written down
    assert P.resolve({**s, "spread": "gpu-socket"}, hw, ENG)[1]["M5_HOME_NODES"] == "3,0,1,2"
    assert P.ranges(P.resolve({**s, "cpus": "gpu-socket-physical"}, hw, ENG)[0]) == "0-47"


def test_desktop_avx512():
    hw = see("desktop-avx512"); s, _ = P.safe(hw)
    assert hw["cpu"]["form"] == "AVX-512" and s["helpers"] == "auto" and P.resolve(s, hw, ENG) == (None, {})
    assert {"off", "16"} <= {c["helpers"] for c in P.candidates(hw, s)} and all(c["spread"] == "no" for c in P.candidates(hw, s))


def test_avx512_needs_every_feature():
    assert P.detect(P.Host(host("Xeon Skylake", A5.replace("avx512_vnni", "").replace("avx512vbmi", ""), [16])))["cpu"]["form"] == "AVX2"


def test_quota_limited():
    hw = see("quota-limited"); s, _ = P.safe(hw)
    assert hw["alloc"]["effective_cpus"] == 8 and s["helpers"] == "off" and s["cpus"] == "gpu-socket"
    assert P.resolve({**s, "helpers": "16"}, hw, ENG)[1]["M5_LANE_WORKERS"] == "4"      # half of what may be used, whatever was asked


def test_no_numa_control():
    hw = see("no-numa-control"); s, _ = P.safe(hw)
    assert len(hw["notes"]) == 4 and hw["alloc"]["allowed_physical"] is None and hw["gpu"]["node"] is None
    assert s["cpus"] == "all" and P.resolve({"helpers": "off", "cpus": "gpu-socket", "spread": "gpu-socket"}, hw, ENG) == (None, {"M5_LANE_STEP": "0"})


def test_cgroup_v1_and_nested_v2():
    assert P.detect(P.Host(host("x", A2, [16], quota=6, v1=True)))["alloc"]["effective_cpus"] == 6
    h = host("x", A2, [16]); h["files"]["/proc/self/cgroup"] = "0::/a/b\n"; h["files"]["/sys/fs/cgroup/a/cpu.max"] = "500000 100000"
    assert P.detect(P.Host(h))["alloc"]["effective_cpus"] == 5


def test_restricted_cpuset_and_empty_machine():
    hw = P.detect(P.Host(host("x", A2, [12] * 8, sockets=2, affinity="60-63", gpu_node=3)))
    assert hw["alloc"]["effective_cpus"] == 4 and P.safe(hw)[0]["cpus"] == "all"          # none of the GPU's socket is allowed
    hw = P.detect(P.Host({"files": {}, "affinity": "0-3", "affinity_control": False}))
    assert hw["gpu"] is None and P.warnings(hw)[0].startswith("STOP") and P.safe(hw)[0]["helpers"] == "off"


def test_other_cards_and_shm():
    hw = P.detect(P.Host(host("x", A2, [16], gpu="NVIDIA GeForce RTX 4090", limit=100, used=62)))
    assert any("only the RTX 3090" in w for w in P.warnings(hw)) and any("GiB of RAM" in w for w in P.warnings(hw))


def test_key_changes_only_with_what_matters(tmp_path, monkeypatch):
    hw = see("shared-epyc"); k = P.key(hw, ENG)[0]
    h = json.loads(json.dumps(HOSTS["shared-epyc"])); h["nvidia_smi"] = h["nvidia_smi"].replace("24200", "300"); h["files"]["/sys/fs/cgroup/memory.current"] = str(120 << 30)
    assert P.key(P.detect(P.Host(h)), ENG)[0] == k                                       # free memory of the moment
    assert P.key(hw, {**ENG, "sha": "f" * 16})[0] != k
    h["files"]["/sys/fs/cgroup/cpu.max"] = "1600000 100000"
    assert P.key(P.detect(P.Host(h)), ENG)[0] != k
    monkeypatch.setattr(P, "STORE", str(tmp_path))
    good = {"settings": {"helpers": "8", "cpus": "all", "spread": "no"}, "accepted": True, "reason": "r", "date": "d"}
    P.store(f"{tmp_path}/{k}.json", {"interactive": good, "batch": {**good, "accepted": False}})
    assert P.choose(hw, ENG, "interactive")[0]["helpers"] == "8" and P.choose(hw, ENG, "batch")[0]["helpers"] == "off"      # a rejected run is not used
    assert P.choose(see("small-avx2"), ENG, "interactive")[0]["helpers"] == "off"                                          # another host's is not used
    P.store(f"{tmp_path}/override.json", {"interactive": {"helpers": "4"}})
    assert P.choose(hw, ENG, "interactive")[1] == "manual override" and "0-47" not in open(f"{tmp_path}/{k}.json").read()


def test_decide():
    a, b = {"helpers": "off"}, {"helpers": "8"}
    assert P.decide([(a, 100), (b, 120), (b, 118), (a, 101)], a)[0] == b
    assert P.decide([(a, 100), (b, 102), (a, 101)], a)[:2] == (a, True)                 # too small
    assert P.decide([(a, 100), (b, 130), (a, 80)], a)[:2] == (a, False)                 # a busy host: nothing saved
    assert P.decide([(a, 100), (b, 125), (b, 99), (a, 101)], a)[0] == a                 # not ahead every time


def test_split_engine():
    hw = see("shared-epyc"); s, _ = P.safe(hw); E = {**ENG, "split": True}; t = {**s, "helpers": "24", "share": "11", "swap": "value"}
    assert P.resolve(t, hw, E)[1] == {"M5_LANE_STEP": "1", "M5_LANE_WORKERS": "23", "M5_LANE_SHARE": "11", "M5_SWAP_VALUE": "1"}
    assert P.resolve(t, hw, ENG)[1] == {"M5_LANE_STEP": "1", "M5_LANE_WORKERS": "16"}   # an older engine is not sent switches it does not know
    assert P.resolve(s, hw, E)[1] == {"M5_LANE_STEP": "0"}
    assert P.check(t) == t
    b = P.safe(hw, E)[0]; mask, env = P.resolve(b, hw, E)                                 # the frozen setup, worked out instead of written down
    assert P.ranges(mask) == "0-47,96-143" and env == {"M5_LANE_STEP": "1", "M5_LANE_WORKERS": "16", "M5_LANE_SHARE": "11", "M5_SWAP_VALUE": "1", "M5_HOME_ANY": "1", "M5_HOME_NODES": "3,0,1,2"}
    assert P.safe(see("small-avx2"), E)[0] == {**P.SAFE, "cpus": "all", "swap": "value"} and P.safe(see("quota-limited"), E)[0]["helpers"] == "off"
    for n in HOSTS:
        h = see(n); f = P.safe(h, E)[0]; c = P.candidates(h, f, E)
        assert c[0] == f and len(c) <= 7 and len({json.dumps(x, sort_keys=True) for x in c}) == len(c)
        for x in c:
            P.check(x); w = P.resolve(x, h, E)[1].get("M5_LANE_WORKERS")
            assert w is None or int(w) <= h["alloc"]["effective_cpus"] // 2


def meas(link_alone, *runs, uses=4):
    return {"form": "AVX2", "expert_mb": 3.342, "uses": uses, "link_error": "", "link_alone": link_alone, "runs": [{"workers": w, "lane_alone": a, "lane": b, "link": l} for w, a, b, l in runs], "flagged": 0}


def test_the_split_of_the_epyc_is_not_given_to_desktops():
    E = {**ENG, "split": True}
    for n in ("desktop-avx2", "desktop-avx512"):                                          # 32 threads each, one memory node, two memory channels
        hw = see(n); s, why = P.safe(hw, E)
        assert hw["alloc"]["effective_cpus"] == 32 and (s["helpers"], s["share"]) != ("16", "11") and "EPYC 7642;" not in why[0]
    assert P.safe(see("desktop-avx2"), E)[0]["helpers"] == "off"                          # nothing measured: the link alone, which cannot be a bad choice by much
    assert P.safe(see("shared-epyc"), E)[0]["share"] == "11"


def test_split_follows_the_measurement():
    assert P.split(meas(7500, (16, 20000, 16500, 7400)))[:2] == ("16", "11")              # memory to spare: the EPYC's split comes out by itself
    assert P.split(meas(7500, (8, 9000, 5000, 5500), (16, 11000, 5100, 5500)))[:2] == ("8", "8")      # the RAM is the limit: more threads do nothing, the fewer are taken
    assert P.split(meas(7500, (8, 9000, 2500, 5200)))[:2] == ("off", "16")                # what the helpers do is taken from the link
    assert P.split(meas(1200, (8, 9000, 8500, 1150)))[:2] == ("8", "14")                  # a slow slot: nearly all of it for the processor, but never all
    assert P.split(meas(1200, (8, 90000, 85000, 1150)))[1] == "15"
    assert P.split(meas(0, (8, 9000, 0, 0)))[0] == "off" and P.split(meas(7500))[0] == "off"
    hw = see("desktop-avx2"); E = {**ENG, "split": True}; s, why = P.safe(hw, E, meas(7500, (8, 9000, 5000, 5500)))
    assert P.resolve(s, hw, E)[1] == {"M5_LANE_STEP": "1", "M5_LANE_WORKERS": "8", "M5_LANE_SHARE": "8", "M5_SWAP_VALUE": "1"} and "GB/s" in why[0]
    hw = see("shared-epyc"); assert P.safe(hw, E, meas(7500, (16, 20000, 16500, 7400)))[0] == P.safe(hw, E)[0]


def test_first_start_measures_once(monkeypatch, tmp_path):
    hw, E, ran = see("desktop-avx2"), {**ENG, "split": True}, []
    monkeypatch.setattr(P, "STORE", str(tmp_path)); monkeypatch.setattr(P, "probe_program", lambda e: ("probe", ""))
    class R: returncode, stderr, stdout = 0, "", json.dumps(meas(7500, (8, 9000, 5000, 5500)))
    monkeypatch.setattr(P.subprocess, "run", lambda c, **k: (ran.append(c), R)[1])
    assert P.wants_probe(hw, E, "interactive") and not P.wants_probe(hw, ENG, "interactive") and not P.wants_probe(see("quota-limited"), {**E, "split": False}, "batch")
    P.probe(hw, E)
    assert [c[2] for c in ran] == ["4", "16"] and max(map(int, ran[0][1].split(","))) == 16
    assert not P.wants_probe(hw, E, "interactive") and not P.wants_probe(hw, E, "batch")
    s, src, _ = P.choose(hw, E, "interactive"); assert (s["helpers"], s["share"]) == ("8", "8") and src.startswith("measured")
    k = P.key(hw, E)[0]; c = P.load(f"{tmp_path}/{k}.json"); c["interactive"] = {"settings": {**s, "share": "5"}, "accepted": True, "reason": "r", "date": "d"}; P.store(f"{tmp_path}/{k}.json", c)
    assert P.choose(hw, E, "interactive")[0]["share"] == "5" and P.choose(hw, E, "batch")[0]["share"] == "8"      # a calibration wins over the measurement
    P.store(f"{tmp_path}/override.json", {"batch": {"helpers": "4"}}); assert P.choose(hw, E, "batch")[1] == "manual override"


def test_a_disturbed_measurement_is_repeated(monkeypatch, tmp_path):
    hw, E, ran = see("desktop-avx2"), {**ENG, "split": True}, []
    monkeypatch.setattr(P, "STORE", str(tmp_path)); monkeypatch.setattr(P, "probe_program", lambda e: ("probe", ""))
    link = iter([7600, 6000, 7500])                                                        # the second one had a neighbour
    def run(c, **k):
        ran.append(c[2]); x = next(link)
        class R: returncode, stderr, stdout = 0, "", json.dumps(meas(x, (8, 9000, 6000, x - 500)))
        return R
    monkeypatch.setattr(P.subprocess, "run", run)
    o = P.probe(hw, E); assert ran == ["4", "16", "16"] and o["batch"]["link_alone"] == 7500


def test_cards():
    seen = [(0, "RTX 3090", 24000), (1, "RTX 3090", 24000), (2, "RTX 3090", 24000)]
    assert [P.pick_cards(x, seen) for x in ("1", "2", "0,2", "1,0")] == ["0", "0,1", "0,2", "1,0"]
    for bad in ("0", "4", "3", "0,3", "1,1", "a", "0,", ""):
        with pytest.raises(SystemExit):
            P.pick_cards(bad, seen)
    with pytest.raises(SystemExit):
        P.up_cards("0,1", ENG, "interactive", adapter="x")


def test_a_failed_measurement_does_not_stop_the_start(monkeypatch, tmp_path):
    hw, E = see("desktop-avx2"), {**ENG, "split": True}
    monkeypatch.setattr(P, "STORE", str(tmp_path)); monkeypatch.setattr(P, "probe_program", lambda e: (None, "no g++"))
    assert P.wants_probe(hw, E, "interactive") and "no g++" in P.probe(hw, E)["error"]
    assert not P.wants_probe(hw, E, "interactive") and P.choose(hw, E, "interactive")[0]["helpers"] == "off"      # not tried again at every start


def test_bad_settings_are_refused():
    for s in ({"cpus": "0-47"}, {"helpers": "many"}, {"x": "1"}, {"share": "17"}, {"share": "0"}, {"swap": "best"}):
        with pytest.raises(SystemExit):
            P.check(s)


def test_failed_start_ends_in_a_working_server(monkeypatch, capsys):
    hw, seen = see("shared-epyc"), []
    monkeypatch.setattr(P, "start", lambda s, *a: (seen.append(s), (s["cpus"] == "all", ""))[1])
    assert P.up({"helpers": "16", "cpus": "gpu-socket", "spread": "gpu-socket"}, hw, ENG, "batch") == 0
    assert len(seen) == 3 and seen[-1] == {**P.SAFE, "cpus": "all"}


def test_warm_up_is_not_measured(monkeypatch, tmp_path):
    hw, seen = see("shared-epyc"), []
    monkeypatch.setattr(P, "STORE", str(tmp_path)); monkeypatch.setattr(P, "up", lambda *a: 0); monkeypatch.setattr(P, "wants_probe", lambda *a: False)
    monkeypatch.setattr(P, "start", lambda s, *a: (seen.append(0), (True, ""))[1])
    def measure(label, level, tokens=300):
        seen[-1] += 1
        return {"e2e_tps": 80 if seen[-1] == 1 else 100, "ttft_max": 0}                 # the first reply of every start is slow
    monkeypatch.setattr(P, "measure", measure)
    P.calibrate(hw, {**ENG, "split": True}, "interactive")
    c = json.load(open(next(tmp_path.glob("*.json"))))["interactive"]
    assert c["accepted"] and all(x["e2e_tps"] == 100 for x in c["raw"])


def test_broken_or_foreign_profiles_are_passed_over(monkeypatch, tmp_path):
    hw = see("shared-epyc"); k = P.key(hw, ENG)[0]; monkeypatch.setattr(P, "STORE", str(tmp_path))
    (tmp_path / f"{k}.json").write_text('{"interactive": {"sett')                       # cut off while it was written
    assert P.choose(hw, ENG, "interactive")[1].startswith("safe defaults")
