"""Adapter formats of Mistral 5 Nano -> the engine's native factors. numpy + stdlib; reads data files only, runs nothing from them.

Row order: NVIDIA's trainer fuses the projections of a recurrent (GDP) mixer into `mixer.in_proj` and stores the rows of those with
Householder steps step by step ([steps, heads, d]); the checkpoint stores them head by head ([heads, steps, d]). B is cut and put
back in the checkpoint's order here (NeMo AutoModel, components/models/nemochonk/state_dict_adapter.py: _fused_sources, _householder_major)."""
import hashlib, json, os, re
import numpy as np

BASE_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
MAX_RANK, MAX_FILE = 256, 8 << 30
DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


class Refused(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def header(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if size < 10 or n > min(size - 8, 200 << 20):
            raise Refused(f"{os.path.basename(path)}: not a safetensors file")
        try:
            h = json.loads(f.read(n), object_pairs_hook=_unique)
        except ValueError as e:
            raise Refused(f"{os.path.basename(path)}: bad header: {e}")
    h.pop("__metadata__", None)
    for k, v in h.items():
        a, b = v["data_offsets"]
        if not 0 <= a <= b <= size - 8 - n:
            raise Refused(f"{k}: data outside the file")
    return h, 8 + n


def _unique(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"{k} appears twice")
        d[k] = v
    return d


def load(path):
    """name -> float32 array"""
    if os.path.getsize(path) > MAX_FILE:
        raise Refused(f"{os.path.basename(path)}: larger than {MAX_FILE >> 30} GiB")
    h, o = header(path)
    m = np.memmap(path, np.uint8, "r")
    out = {}
    for k, v in h.items():
        if v["dtype"] not in DT:
            raise Refused(f"{k}: dtype {v['dtype']} is not supported (F32, F16, BF16)")
        a, b = v["data_offsets"]
        t = DT[v["dtype"]]
        if any(not isinstance(d, int) or d < 1 for d in v["shape"]) or int(np.prod(v["shape"], dtype=object)) * np.dtype(t).itemsize != b - a:
            raise Refused(f"{k}: shape {v['shape']} does not match its {b - a} bytes")
        x = np.frombuffer(m[o + a:o + b].tobytes(), t).reshape(v["shape"])
        x = (x.astype(np.uint32) << 16).view(np.float32) if v["dtype"] == "BF16" else x.astype(np.float32)
        if not np.isfinite(x).all():
            raise Refused(f"{k}: a value is not finite")
        out[k] = x
    return out


def save(path, tensors):
    h, off = {}, 0
    ts = {k: np.ascontiguousarray(v, np.float32) for k, v in tensors.items()}
    for k, v in ts.items():
        h[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + v.nbytes]}
        off += v.nbytes
    j = json.dumps(h).encode()
    j += b" " * (-len(j) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(len(j).to_bytes(8, "little") + j)
        for v in ts.values():
            f.write(v.tobytes())
    os.replace(tmp, path)


def base_headers(base):
    h = {}
    for f in sorted(os.listdir(base)):
        if f.endswith(".safetensors"):
            for k, v in header(os.path.join(base, f))[0].items():
                if k in h:
                    raise Refused(f"base: {k} in two shards")
                h[k] = dict(v, file=f)
    return h


def modules(params, heads):
    """trainer module -> {in, out, parts: [native weight, first row, rows, heads or None]}; layer numbers from the checkpoint's own pattern"""
    p, g = params["hybrid_layer_pattern"], params["gdp"]
    st, val, key = g["num_householder"], g["n_v_heads"] * g["v_head_dim"], g["n_qk_heads"] * g["qk_head_dim"]
    fused = [("wo_gate", val, None), ("wv", st * val, g["n_v_heads"]), ("wk", st * key, g["n_qk_heads"]), ("wq", key, None),
             ("w_beta", st * g["n_v_heads"], g["n_v_heads"]), ("w_decay", g["n_v_heads"], None)]
    out, i, layer = {}, 0, 0
    if len(p) != params["n_layers"]:
        raise Refused("base: hybrid_layer_pattern does not have n_layers symbols")

    def add(mod, parts):
        shapes = [heads[n]["shape"] for n, *_ in parts]
        if any(heads[n]["dtype"] != "BF16" or s[1] != shapes[0][1] or s[0] != r for (n, _, r, _), s in zip(parts, shapes)):
            raise Refused(f"base: unexpected type or shape under {mod}")
        out[mod] = {"in": shapes[0][1], "out": sum(s[0] for s in shapes), "parts": parts, "steps": st, "layer": layer}

    while i < len(p):
        t, n = f"model.language_model.layers.{layer}.", f"layers.{i}."
        one = lambda a, b, pre=n: add(t + a, [(f"{pre}{b}.weight", 0, heads[f"{pre}{b}.weight"]["shape"][0], None)])
        if p[i] == "M":
            parts, at = [], 0
            for leaf, rows, hd in fused:
                parts.append((f"{n}attention.{leaf}.weight", at, rows, hd))
                at += rows
            add(t + "mixer.in_proj", parts)
            one("mixer.out_proj", "attention.wo")
        elif p[i] == "*":
            for a, b in zip("qkvo", ("wq", "wk", "wv", "wo")):
                one(f"self_attn.{a}_proj", "attention." + b)
        elif p[i] == "-":
            one("mlp.up_proj", "ffn.ffn.w1"), one("mlp.down_proj", "ffn.ffn.w2")
        else:
            raise Refused(f"base: unknown block {p[i]!r}")
        if p[i] in "M*" and p[i + 1:i + 2] == "E":
            pre = f"layers.{i}."
            if pre + "gate.weight" not in heads:
                pre = f"layers.{i + 1}."
            for a, b in (("fc1_latent_proj", "routed_expert_down_proj"), ("fc2_latent_proj", "routed_expert_up_proj"),
                         ("shared_experts.up_proj", "shared_experts.w1"), ("shared_experts.down_proj", "shared_experts.w2")):
                one("moe." + a, b, pre)
            i += 1
        i += 1
        layer += 1
    return out


OFF = {"use_dora": "DoRA", "use_rslora": "rank-stabilised scaling", "lora_bias": "LoRA bias", "rank_pattern": "per-module ranks", "alpha_pattern": "per-module alphas",
       "modules_to_save": "whole trained modules", "layer_replication": "layer replication", "trainable_token_indices": "trained tokens", "target_parameters": "parameter targets",
       "fan_in_fan_out": "transposed weights", "use_qalora": "QALoRA", "use_bdlora": "BD-LoRA", "alora_invocation_tokens": "activated LoRA", "megatron_config": "Megatron LoRA",
       "arrow_config": "Arrow", "velora_config": "VeLoRA", "monteclora_config": "MonteCLoRA", "kasa_config": "KaSA"}


def read_adapter(folder):
    """-> format, config, rank, alpha, {module: (A, B)}, files"""
    P = lambda n: os.path.join(folder, n)
    peft, nemo = os.path.isfile(P("adapter_config.json")), os.path.isfile(P("lora_config.json"))
    if peft == nemo:
        raise Refused("need either adapter_config.json (PEFT) or lora_config.json (native NeMo style), and only one of them")
    cfgf, datf = ("adapter_config.json", "adapter_model.safetensors") if peft else ("lora_config.json", "lora_adapter.safetensors")
    if not os.path.isfile(P(datf)):
        raise Refused(f"{datf} is missing")
    with open(P(cfgf)) as f:
        cfg = json.load(f)
    if peft and cfg.get("peft_type") != "LORA":
        raise Refused(f"peft_type {cfg.get('peft_type')!r} is not LORA")
    if cfg.get("bias", "none") not in ("none", None):
        raise Refused(f"trained biases (bias={cfg['bias']!r}) are not supported")
    for k, what in OFF.items():
        if cfg.get(k):
            raise Refused(f"{what} ({k}) is not supported")
    base = cfg.get("base_model_name_or_path") if peft else cfg.get("base_model")
    if base != BASE_ID:
        raise Refused(f"base model {base!r}, expected {BASE_ID!r}")
    r, alpha = cfg.get("r"), cfg.get("lora_alpha" if peft else "alpha")
    if type(r) is not int or not 1 <= r <= MAX_RANK:
        raise Refused(f"rank {r!r} is outside 1..{MAX_RANK}")
    if type(alpha) not in (int, float) or not np.isfinite(alpha):
        raise Refused(f"alpha {alpha!r} is not a number")
    rx = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$" if peft else r"^(.+)\.lora_([AB])$")
    pairs = {}
    for k, x in load(P(datf)).items():
        m = rx.match(k)
        if not m:
            raise Refused(f"unsupported tensor {k}")
        pairs.setdefault(m[1], {})[m[2]] = x
    if not pairs:
        raise Refused("the adapter holds no tensors")
    for m, ab in pairs.items():
        if len(ab) != 2:
            raise Refused(f"{m}: lora_{'A' if 'B' in ab else 'B'} is missing")
        if ab["A"].ndim != 2 or ab["B"].ndim != 2 or ab["A"].shape[0] != r or ab["B"].shape[1] != r:
            raise Refused(f"{m}: factors {ab['A'].shape}, {ab['B'].shape} do not have rank {r}")
    if not peft and "target_modules" in cfg and set(cfg["target_modules"]) != set(pairs):
        raise Refused(f"target_modules and tensors differ: {sorted(set(cfg['target_modules']) ^ set(pairs))[0]}")
    return ("peft" if peft else "nemo-native"), cfg, r, float(alpha), {m: (ab["A"], ab["B"]) for m, ab in pairs.items()}, [P(cfgf), P(datf)]


def to_native(pairs, mods, scale):
    """{native weight: (A, B, scale)}, every row of every B used exactly once"""
    byname = {parts[0][0][:-7]: m for m, d in mods.items() if len(parts := d["parts"]) == 1}   # adapters that name the checkpoint's own tensors
    split = {n[:-7] for d in mods.values() if len(d["parts"]) > 1 for n, *_ in d["parts"]}
    out = {}
    for m, (A, B) in sorted(pairs.items()):
        if m in split:
            parts, cols, rows, steps = [(m + ".weight", 0, None, None)], None, None, 1
            d = next(d for d in mods.values() if any(n == m + ".weight" for n, *_ in d["parts"]))
            rows = next(r for n, _, r, _ in d["parts"] if n == m + ".weight")
            parts, cols = [(m + ".weight", 0, rows, None)], d["in"]
        else:
            d = mods.get(m) or mods.get(byname.get(m))
            if d is None:
                raise Refused(f"unsupported target {m}")
            parts, cols, rows, steps = d["parts"], d["in"], d["out"], d["steps"]
        if A.shape[1] != cols or B.shape[0] != rows:
            raise Refused(f"{m}: factors for a {B.shape[0]} x {A.shape[1]} matrix, the base has {rows} x {cols}")
        for n, at, k, hd in parts:
            b = B[at:at + k]
            if hd:
                b = b.reshape(steps, hd, -1, b.shape[1]).transpose(1, 0, 2, 3).reshape(k, -1)
            if n in out:
                raise Refused(f"{n} is changed by two modules")
            out[n] = (A, b, scale)
    return out


def write_native(path, nat):
    t = {}
    for n, (A, B, s) in nat.items():
        t[n + ".lora_A"], t[n + ".lora_B"], t[n + ".lora_scale"] = A, B, np.array([s], np.float32)
    save(path, t)
