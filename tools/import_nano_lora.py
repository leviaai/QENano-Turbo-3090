#!/usr/bin/env python3
"""Repackage a trainer export (adapter.json + adapter.safetensors, format nano-lora-v1) as the NeMo-native pair the engine loads.

    import_nano_lora.py EXPORT_DIR OUT_DIR

Only names and config change; the factors are copied value for value. The base revision is not written here:
state it afterwards with `nanoctl.py bind`, with the evidence for it."""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import nanofmt as nf


def main(src, dst):
    with open(os.path.join(src, "adapter.json")) as f:
        meta = json.load(f)
    if meta.get("format") != "nano-lora-v1":
        raise nf.Refused(f"format {meta.get('format')!r} is not nano-lora-v1")
    r, alpha = meta["trial"]["rank"], meta["trial"]["alpha"]
    t = nf.load(os.path.join(src, "adapter.safetensors"))
    if set(t) != set(meta["targets"]):
        raise nf.Refused(f"adapter.json and tensors differ: {sorted(set(t) ^ set(meta['targets']))[:3]}")
    out = {}
    for k, v in t.items():
        mod, ab = k.rsplit(".", 1)
        if ab not in ("A", "B") or v.ndim != 2 or v.shape[0 if ab == "A" else 1] != r:
            raise nf.Refused(f"unexpected tensor {k} {v.shape}")
        out[f"{mod}.lora_{ab}"] = v
    os.makedirs(dst, exist_ok=True)
    nf.save(os.path.join(dst, "lora_adapter.safetensors"), out)
    mods = sorted({k.rsplit(".", 1)[0] for k in out})
    with open(os.path.join(dst, "lora_config.json"), "w") as f:
        json.dump({"base_model": nf.BASE_ID, "r": r, "alpha": alpha, "target_modules": mods}, f, indent=1)
    back = nf.load(os.path.join(dst, "lora_adapter.safetensors"))
    if len(back) != len(t) or not all(np.array_equal(back[k[:-1] + "lora_" + k[-1]], v) for k, v in t.items()):
        raise nf.Refused("the written file differs from the export")
    zero = [k for k, v in t.items() if not v.any()]
    print(json.dumps({"modules": len(mods), "rank": r, "alpha": alpha, "trained_on": meta["base"], "all_zero_tensors": len(zero), "out": dst}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        main(*sys.argv[1:])
    except nf.Refused as e:
        sys.exit(f"refused: {e}")
