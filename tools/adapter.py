#!/usr/bin/env python3
"""Make a finetune ready to serve. adapter.py SOURCE [STRENGTH] -> prints the ready folder; prints nothing if SOURCE is an empty slot.
SOURCE: a folder or .zip in any of the three formats, or a folder that holds exactly one of those. The source itself is never changed."""
import hashlib, json, os, re, shutil, subprocess, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nanofmt as nf
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "run", "adapters")
PAIRS = {"adapter.json": "adapter.safetensors", "lora_config.json": "lora_adapter.safetensors", "adapter_config.json": "adapter_model.safetensors"}
# revisions whose weights, params and tokenizer have the same hashes as the served one (file lists compared 2026-12-27; only README.md differs)
SAME = {nf.REVISION, "001e8a39c5a0559a4da5683056bcc5547f0a2a18"}


def kind(d):
    k = [c for c, w in PAIRS.items() if os.path.isfile(f"{d}/{c}") and os.path.isfile(f"{d}/{w}")]
    if len(k) > 1:
        raise nf.Refused(f"{d} holds more than one adapter format: {k}")
    return k[0] if k else None


def unzip(path):
    """only the adapter's own files, by name; nothing else in the archive is written"""
    d = os.path.join(OUT, "unzipped", re.sub(r"[^A-Za-z0-9_-]+", "-", os.path.basename(path)[:-4]) + "-" + nf.sha256(path)[:8])
    want = set(PAIRS) | set(PAIRS.values()) | {"nano-parent.json"}
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            n = os.path.basename(i.filename)
            if n in want and not i.is_dir():
                if i.file_size > nf.MAX_FILE or os.path.exists(f"{d}/{n}"):
                    raise nf.Refused(f"{path}: {n} is too large or there twice")
                with z.open(i) as a, open(f"{d}/{n}", "wb") as b:
                    shutil.copyfileobj(a, b)
    return d


def find(src):
    if src.endswith(".zip"):
        return unzip(src)
    if kind(src):
        return src
    inner = [os.path.join(src, x) for x in sorted(os.listdir(src))]
    inner = [x for x in inner if (os.path.isdir(x) and kind(x)) or x.endswith(".zip")]
    if len(inner) > 1:
        raise nf.Refused("more than one finetune in the slot, choose with `nanocode switch`: " + ", ".join(map(os.path.basename, inner)))
    if inner:
        return find(inner[0])
    left = [x for x in os.listdir(src) if x != "README.md" and not x.startswith(".")]
    if left:
        raise nf.Refused(f"{src} holds files but no known adapter pair: {left[:5]}")


def main(src, strength=1.0):
    if not os.path.exists(src):
        raise nf.Refused(f"{src} does not exist")
    if not 0 < strength <= 1.5:
        raise nf.Refused("strength must be above 0 and at most 1.5")
    d = find(os.path.abspath(src))
    if not d:
        return
    k = kind(d)
    if not k:
        raise nf.Refused(f"{src}: no known adapter pair inside")
    if k != "adapter.json" and strength == 1:
        return print(d)                                      # served as it is
    name = os.path.basename(d) if os.path.basename(d) != "export" else "finetune"
    out = os.path.join(OUT, f"{name}-{nf.sha256(d + '/' + PAIRS[k])[:8]}" + ("" if strength == 1 else f"-s{round(strength * 100):03d}"))
    shutil.rmtree(out, ignore_errors=True)
    if k == "adapter.json":
        rev = json.load(open(f"{d}/{k}")).get("base")
        if rev not in SAME:
            raise nf.Refused(f"trained on base revision {rev}, which was never compared with the served {nf.REVISION}. Compare the two file lists on Hugging Face first")
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/import_nano_lora.py"), d, out], check=True, stdout=sys.stderr)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/nanoctl.py"), "bind", "--adapter", out, "--revision", nf.REVISION, "--evidence", f"adapter.json states base {rev}; same file hashes as the served revision"], check=True, stdout=sys.stderr)
        k = "lora_config.json"
    else:
        os.makedirs(out)
        for f in (k, PAIRS[k], "nano-parent.json"):
            if os.path.isfile(f"{d}/{f}"):
                shutil.copy(f"{d}/{f}", out)
    if strength != 1:
        c = json.load(open(f"{out}/{k}"))
        a = "lora_alpha" if k == "adapter_config.json" else "alpha"
        c[a] *= strength
        json.dump(c, open(f"{out}/{k}", "w"), indent=1)
    print(out)


if __name__ == "__main__":
    try:
        main(sys.argv[1], *map(float, sys.argv[2:3]))
    except (nf.Refused, subprocess.CalledProcessError, zipfile.BadZipFile) as e:
        sys.exit(f"refused: {e}")
