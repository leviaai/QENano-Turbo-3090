#!/usr/bin/env python3
"""The finetunes nanocode knows: everything in adapter/, plus folders or zips added by path (run/finetunes.txt).
finetunes.py list | pick [NUMBER|NAME] | add PATH | alias SERVED_NAME"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adapter
ROOT = adapter.ROOT; SLOT = ROOT + "/adapter"; REG = ROOT + "/run/finetunes.txt"; STATE = ROOT + "/run/state.json"


def usable(p):
    return (p.endswith(".zip") and os.path.isfile(p)) or (os.path.isdir(p) and adapter.kind(p) is not None)


def known():
    ps = [SLOT] + [f"{SLOT}/{x}" for x in sorted(os.listdir(SLOT))]
    if os.path.isfile(REG):
        ps += open(REG).read().splitlines()
    seen = []
    for p in ps:
        if p and usable(p) and p not in seen:
            seen.append(p)
    return [("base", "base")] + [(re.sub(r"\.zip$", "", os.path.basename(p)), p) for p in seen]


def loaded():
    """what the running server was started with: 'base', a folder, or None"""
    try:
        s = json.load(open(STATE))
        with open(f"/proc/{s['pid']}/stat") as f:
            if f.read().rsplit(")", 1)[1].split()[19] != s["start"]:
                return None
        return s["adapter"] or "base"
    except (OSError, KeyError, ValueError, IndexError):
        return None


def alias(served):
    m = re.fullmatch(r"nano-(.+)-[0-9a-f]{12}", served)
    return m[1] if m else "base"


def show(out=sys.stdout):
    now, ks = loaded(), known()
    for i, (n, p) in enumerate(ks):
        print(f" {'*' if p == now else ' '} {i}  {n:<24} {'the plain model' if p == 'base' else p}", file=out)
    if now and now not in [p for _, p in ks]:
        print(f" *    {os.path.basename(now):<24} {now}", file=out)
    print("\n * = loaded now" if now else "\n the engine is not running", file=out)


def main(cmd, *a):
    if cmd == "list":
        show()
    elif cmd == "alias":
        print(alias(a[0]))
    elif cmd == "add":
        p = os.path.abspath(a[0])
        if not usable(p):
            sys.exit(f"{p}: not a finetune folder or zip (see adapter/README.md)")
        if p not in [x for _, x in known()]:
            os.makedirs(os.path.dirname(REG), exist_ok=True)
            open(REG, "a").write(p + "\n")
        show()
    elif cmd == "pick":
        ks, want = known(), a[0] if a else None
        if want is None:
            show(sys.stderr)
            print("\nnumber or name (Enter: leave it as it is): ", end="", file=sys.stderr, flush=True)
            want = sys.stdin.readline().strip()
            if not want:
                return
        hit = [p for i, (n, p) in enumerate(ks) if want in (str(i), n)]
        if not hit and os.path.exists(want):
            hit = [os.path.abspath(want)]
        if len(hit) != 1:
            sys.exit(f"{want}: " + ("no such finetune; see  nanocode list" if not hit else "more than one has this name; use its number"))
        print(hit[0])


if __name__ == "__main__":
    main(*sys.argv[1:])
