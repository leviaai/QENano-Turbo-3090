"""The importer against an independent reference (full matrices, the trainer's own reorder rule), and every reason to refuse."""
import json, os, sys
import numpy as np, pytest
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/tools")
import nanofmt as nf
P = json.load(open(R + "/compat/params.json"))
H = json.load(open(R + "/compat/tensor-headers.json"))
MODS = nf.modules(P, H)
L = "model.language_model.layers."


def trainer_order(w, heads, steps):                       # what NVIDIA's _householder_major does to released rows, written with explicit loops
    d = w.shape[0] // (heads * steps)
    out = np.empty_like(w)
    for h in range(heads):
        for s in range(steps):
            out[(s * heads + h) * d:(s * heads + h + 1) * d] = w[(h * steps + s) * d:(h * steps + s + 1) * d]
    return out


def test_every_dense_text_projection_once():
    names = [n for d in MODS.values() for n, *_ in d["parts"]]
    assert len(MODS) == 216 and len(names) == len(set(names)) == 376
    leaf = ("attention.wq", "attention.wk", "attention.wv", "attention.wo", "attention.wo_gate", "attention.w_beta", "attention.w_decay", "routed_expert_down_proj", "routed_expert_up_proj", "shared_experts.w1", "shared_experts.w2", "ffn.ffn.w1", "ffn.ffn.w2")
    assert set(names) == {k for k in H if k.startswith("layers.") and k.split(".", 2)[2][:-7] in leaf and k.endswith(".weight")}


def test_fused_rows_match_the_trainer():
    g = np.random.default_rng(3)
    m = L + "2.mixer.in_proj"
    A, B = g.standard_normal((3, 3072), np.float32), g.standard_normal((18528, 3), np.float32)
    nat = nf.to_native({m: (A, B)}, MODS, 2.0)
    assert len(nat) == 6
    released = {n.split(".")[-2]: b for n, (_, b, _) in nat.items()}
    fused = np.concatenate([released["wo_gate"], trainer_order(released["wv"], 24, 3), trainer_order(released["wk"], 24, 3), released["wq"], trainer_order(released["w_beta"], 24, 3), released["w_decay"]])
    assert np.array_equal(fused, B)
    assert not np.array_equal(released["wk"], B[1536 + 4608:1536 + 4608 + 9216])   # a plain cut would be wrong


def test_marked_rows():
    """one row of the trainer's in_proj: Householder step 2, head 5, channel 7 of k -> native head 5, step 2"""
    m = L + "0.mixer.in_proj"
    B = np.zeros((18528, 1), np.float32)
    B[1536 + 4608 + (2 * 24 + 5) * 128 + 7] = 1
    nat = nf.to_native({m: (np.ones((1, 3072), np.float32), B)}, MODS, 1.0)
    hit = {n: np.flatnonzero(b).tolist() for n, (_, b, _) in nat.items() if b.any()}
    assert hit == {"layers.0.attention.wk.weight": [(5 * 3 + 2) * 128 + 7]}


def test_layer_numbers():
    assert set(json.load(open(R + "/tests/trainer_modules.json"))) == set(MODS)   # the module list saved by a real NeMo training run
    f = lambda m: MODS[L + m]["parts"][0][0]
    assert f("1.mlp.up_proj") == "layers.1.ffn.ffn.w1.weight"
    assert f("5.self_attn.q_proj") == "layers.5.attention.wq.weight" and H["layers.5.attention.wq.weight"]["shape"] == [4096, 3072]
    assert f("6.mixer.in_proj") == "layers.7.attention.wo_gate.weight" and f("43.mlp.down_proj") == "layers.71.ffn.ffn.w2.weight"


@pytest.fixture
def ad(tmp_path):
    def make(fmt="nemo", cfg=None, edit=None, dtype=None):
        g = np.random.default_rng(5)
        t = {L + "5.self_attn.k_proj": (3072, 256), L + "1.mlp.up_proj": (3072, 12288)}
        w = {}
        for m, (i, o) in t.items():
            a, b = g.standard_normal((2, i), np.float32), g.standard_normal((o, 2), np.float32)
            pre, suf = ("base_model.model.", ".weight") if fmt == "peft" else ("", "")
            w[f"{pre}{m}.lora_A{suf}"], w[f"{pre}{m}.lora_B{suf}"] = a, b
        if edit:
            edit(w)
        c = {"peft_type": "LORA", "base_model_name_or_path": nf.BASE_ID, "r": 2, "lora_alpha": 4, "bias": "none"} if fmt == "peft" else {"base_model": nf.BASE_ID, "r": 2, "alpha": 4}
        c.update(cfg or {})
        d = tmp_path / fmt
        d.mkdir(exist_ok=True)
        (d / ("adapter_config.json" if fmt == "peft" else "lora_config.json")).write_text(json.dumps(c))
        nf.save(str(d / ("adapter_model.safetensors" if fmt == "peft" else "lora_adapter.safetensors")), w)
        return str(d)
    return make


def run(d):
    fmt, cfg, r, al, pairs, _ = nf.read_adapter(d)
    return nf.to_native(pairs, MODS, al / r)


def test_formats_agree(ad):
    a, b = run(ad("nemo")), run(ad("peft"))
    assert a.keys() == b.keys() and all(np.array_equal(a[k][i], b[k][i]) for k in a for i in (0, 1)) and all(a[k][2] == b[k][2] == 2 for k in a)


first = lambda w: next(iter(w))
BAD = [("missing B", None, lambda w: w.pop(L + "5.self_attn.k_proj.lora_B"), "lora_B is missing"),
       ("NaN", None, lambda w: w[first(w)].__setitem__((0, 0), np.nan), "not finite"),
       ("shape", None, lambda w: w.__setitem__(L + "5.self_attn.k_proj.lora_B", np.ones((255, 2), np.float32)), "the base has"),
       ("rank", {"r": 3}, None, "do not have rank"), ("rank 0", {"r": 0}, None, "outside"), ("alpha", {"alpha": None}, None, "not a number"),
       ("unknown target", None, lambda w: w.update({L + "5.moe.gate.lora_A": np.ones((2, 3072), np.float32), L + "5.moe.gate.lora_B": np.ones((512, 2), np.float32)}), "unsupported target"),
       ("layer outside", None, lambda w: w.update({L + "44.mlp.up_proj.lora_A": np.ones((2, 3072), np.float32), L + "44.mlp.up_proj.lora_B": np.ones((12288, 2), np.float32)}), "unsupported target"),
       ("extra tensor", None, lambda w: w.update({L + "5.self_attn.k_proj.bias": np.ones(256, np.float32)}), "unsupported tensor"),
       ("draft head", None, lambda w: w.update({"model.language_model.mtp.layers.0.block.moe.fc1_latent_proj.lora_A": np.ones((2, 3072), np.float32), "model.language_model.mtp.layers.0.block.moe.fc1_latent_proj.lora_B": np.ones((768, 2), np.float32)}), "unsupported target"),
       ("two names of one matrix", None, lambda w: w.update({"layers.5.attention.wk.lora_A": np.ones((2, 3072), np.float32), "layers.5.attention.wk.lora_B": np.ones((256, 2), np.float32)}), "changed by two"),
       ("other base", {"base_model": "mistralai/Other"}, None, "base model"), ("DoRA", {"use_dora": True}, None, "DoRA"), ("rslora", {"use_rslora": True}, None, "rank-stabilised"),
       ("rank pattern", {"rank_pattern": {"x": 4}}, None, "per-module ranks"), ("bias", {"bias": "all"}, None, "biases"), ("modules_to_save", {"modules_to_save": ["lm_head"]}, None, "whole trained")]


@pytest.mark.parametrize("cfg,edit,why", [b[1:] for b in BAD], ids=[b[0] for b in BAD])
def test_refused(ad, cfg, edit, why):
    with pytest.raises(nf.Refused, match=why):
        run(ad("nemo", cfg, edit))


def test_transformers_fused_qkv_is_refused(ad):           # its row order is not documented here
    with pytest.raises(nf.Refused, match="in_proj_qkv"):
        run(ad("nemo", None, lambda w: w.update({L + "0.self_attn.in_proj_qkv.lora_A": np.ones((2, 3072), np.float32), L + "0.self_attn.in_proj_qkv.lora_B": np.ones((16896, 2), np.float32)})))


def test_not_safetensors(ad):
    d = ad("nemo")
    open(d + "/lora_adapter.safetensors", "wb").write(b"PK\x03\x04" + b"\0" * 64)
    with pytest.raises(nf.Refused, match="not a safetensors"):
        run(d)


def test_duplicate_key(ad):
    d = ad("nemo")
    k = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    open(d + "/lora_adapter.safetensors", "wb").write(len(k).to_bytes(8, "little") + k + b"\0" * 4)
    with pytest.raises(nf.Refused, match="twice"):
        run(d)
