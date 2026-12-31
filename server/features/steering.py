"""Activation steering in the server, shared by the 27B and the Flash-Next engine wrappers (engine.py) and their
app.py: the engine calls (qe_capi.h tier 10) as a mixin, and the request field "steering".

Vectors are loaded by the engine at start (QE_STEER=<file.gguf>[:scale], QE_STEER_DIR=<dir>,
QE_STEER_DEFAULT=<name>). A request picks one with
    "steering": false | "<name>" | {"vector": name, "scale": s, "mode": "add"|"project", "layers": [lo, hi]}
(absent or true: the server default; "ablate": true / false is an alias of true / false). GET /v1/steering lists the loaded vectors and their defaults.
"""
import ctypes
import json

_SIGS = {
    "qe_set_steering": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]),
    "qe_set_steering_ex": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int]),
    "qe_steer_dial": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float] + [ctypes.c_int] * 10 + [ctypes.c_float]),
    "qe_steer_floor": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]),
    "qe_steer_gate": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]),
    "qe_steer_limit": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
    "qe_steer_begin": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]),
    "qe_steer_opened": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]),
    "qe_slot_steered": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_int]),
    "qe_steer_state": (None, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]),
    "qe_steer_ends": (ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]),
    "qe_steer_knob": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_float]),
    "qe_steer_info": (ctypes.c_char_p, [ctypes.c_void_p]),
    "qe_capture": (ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_float)]),
}
def _dropped_note(info, name):
    """the start-up drop reason of a vector (by name: the file stem), or of all dropped vectors, for an error message"""
    d = info.get("dropped") or []
    if name is not None:
        d = [x for x in d if x.get("file", "").rsplit("/", 1)[-1].rsplit(".", 1)[0] == name or x.get("file", "").endswith("=" + name)]
    return ("; dropped at start: " + "; ".join("%s (%s)" % (x.get("file"), x.get("reason")) for x in d)) if d else ""


DEFAULT = (-2, 1.0, -1, -1, -1)  # the server default vector with its defaults
OFF = (-1, 1.0, -1, -1, -1)


class SteeringMixin:
    """Engine methods for steering; needs self.lib (ctypes.CDLL) and self.h (the engine handle). Engines without
    the calls: no vectors, set_steering only accepts the default / off, capture raises."""

    def _steer_fn(self, name):
        f = getattr(self.lib, name, None)
        if f is not None:
            f.restype, f.argtypes = _SIGS[name]
        return f

    def steer_info(self):
        """{"default": name or None, "vectors": [{name, mode, layers, scale (the defaults), file_layers,
        modes: {add|project: {layers, scale}}, description, intended, file}]}"""
        f = self._steer_fn("qe_steer_info")
        if f is None:
            return {"default": None, "vectors": [], "dropped": []}
        return json.loads(f(self.h).decode("utf-8", "replace"))

    def set_steering(self, vec=-2, scale=1.0, mode=-1, lo=-1, hi=-1):
        """Steering of the next start: vector index (steer_info order), -1 off, -2 the server default; scale
        multiplies the mode's sidecar scale; mode -1 (the vector's default) / 0 add / 1 project; lo, hi the layer
        range (-1, -1: the mode's default; else inside the vector's file_layers). The engine keys its cached
        prefixes / checkpoints / archive by (vector, mode, layers, scale)."""
        ex, one = self._steer_fn("qe_set_steering_ex"), self._steer_fn("qe_set_steering")
        if ex is not None:
            r = ex(self.h, int(vec), float(scale), int(mode), int(lo), int(hi))
        elif one is not None:
            if (mode, lo, hi) != (-1, -1, -1):
                raise ValueError("this engine has no per-request steering mode / layers (qe_set_steering_ex)")
            r = one(self.h, int(vec), float(scale))
        else:
            if vec not in (-1, -2):
                raise ValueError("this engine has no activation steering")
            return
        if r != 0:
            raise ValueError("bad steering selection: vector %d, mode %d, layers %d..%d" % (vec, mode, lo, hi))

    def steer_dial(self, slot, sel, d, end_tok, open_tok=-1):
        """Steering inside the reply of a slot that was started without: d from split_dial. end_tok: the token behind which
        the answer begins (-1: at once); open_tok: the model opens its thinking itself with this token, a reply that
        begins with another one is the answer."""
        f = self._steer_fn("qe_steer_dial")
        if f is None or not f(self.h, int(slot), int(sel[0]), float(sel[1]), int(sel[2]), int(sel[3]), int(sel[4]),
                              int(end_tok), int(open_tok), d["after"], d["ramp"], d["until"], int(d["live"]), int(d["snap"]), d["hold"]):
            raise ValueError("the engine refused the steering dial")
        if d.get("floor"):
            f = self._steer_fn("qe_steer_floor")
            if f is None or not f(self.h, int(slot), (ctypes.c_float * 6)(*d["floor"])):
                raise ValueError("the engine refused the steering floor")
        if d.get("gate") or d.get("avoid"):
            f, (vec, above, mix) = self._steer_fn("qe_steer_gate"), d.get("gate") or (-1, 0.0, d["floor"][3:])
            if f is None or not f(self.h, int(slot), int(vec), float(above), int(d["avoid"]), (ctypes.c_float * 3)(*mix)):
                raise ValueError('the engine refused "steering.when" / "avoid" (the detector has to belong to the block of the vector or an earlier one)')

        if d.get("gate") and d["limit"]:
            f = self._steer_fn("qe_steer_limit")
            if f is None or not f(self.h, int(slot), d["limit"]):
                raise ValueError('the engine refused "steering.limit"')
        if d.get("rewind") and self._steer_fn("qe_steer_opened") is None:
            raise ValueError('"steering.rewind" needs a newer engine library: delete build_mistral5 and run ./qenano setup')
        b = d.get("begin")
        if d.get("gate") and b and (b["above"] is not None or b["push"]):
            f, above = self._steer_fn("qe_steer_begin"), b["above"]
            if f is None and b["push"] or f is not None and not f(self.h, int(slot), int(above is not None), float(above or 0.0), int(b["push"])):
                raise ValueError("the engine refused the beginning of the steering gate")

    def steer_opened(self, slot):
        """(position of the first row of this reply that opened its gate or -1, positions in front of this one have been looked at)"""
        f, o = self._steer_fn("qe_steer_opened"), (ctypes.c_int * 2)(-1, -1)
        if f is not None:
            f(self.h, int(slot), o)
        return o[0], o[1]

    def slot_steered(self, slot):
        """(tokens of this reply that a gated steering pushed, has it let go)"""
        f = self._steer_fn("qe_slot_steered")
        n = f(self.h, int(slot)) if f is not None else 0
        return (n, False) if n >= 0 else (-1 - n, True)

    def steer_state(self):
        """(tokens pushed by gated steerings since the start, ms since the last one or -1)"""
        f, o = self._steer_fn("qe_steer_state"), (ctypes.c_longlong * 2)(0, -1)
        if f is not None:
            f(self.h, o)
        return o[0], o[1]

    def steer_ends(self, ids):
        f = self._steer_fn("qe_steer_ends")
        return bool(f is not None and f(self.h, (ctypes.c_int * len(ids))(*ids), len(ids)))

    def steer_knob(self, f):
        fn = self._steer_fn("qe_steer_knob")
        return bool(fn is not None and fn(self.h, float(f)))

    def capture(self, ids, r0, layers, hidden):
        """Mean layer-output residual over the positions [r0, len(ids)) of a fresh unsteered prefill: a flat ctypes
        float array of layers * hidden (layer-major)."""
        f = self._steer_fn("qe_capture")
        if f is None:
            raise RuntimeError("this engine has no activation capture (qe_capture)")
        out = (ctypes.c_float * (layers * hidden))()
        arr = (ctypes.c_int * len(ids))(*ids)
        if f(self.h, arr, len(ids), int(r0), out) != 0:
            raise RuntimeError("capture failed (prompts in flight or no free slot)")
        return out


LIMIT = 6  # tokens: measured with "avoid French", 24 short requests for French: 0 loops, 3 without a limit
_DIAL = {"start", "after", "ramp", "until", "live", "snap", "hold", "level", "avoid", "when", "limit", "rewind"}
PUSH = 3  # tokens pushed at the beginning of an answer that is written again without given words: 8 answers after French thinking became English 2, 3, 7 times with 1, 2, 3


def with_default(info, body):
    """A request that says nothing about steering follows the setting of POST /v1/steering/default (info["runtime"]), if there is one"""
    if info.get("runtime") is None or "steering" in body or "ablate" in body:
        return body
    return dict(body, steering=info["runtime"])


def check(info, st):
    """ValueError unless this "steering" would be accepted from a request"""
    plain, d = split_dial({"steering": st})
    sel = resolve_steering(info, plain)
    if d is not None:
        floor_of(info, sel, d), gate_of(info, d)


def split_dial(body):
    """"steering" with any of start ("answer": behind the thinking, the default; "reply": from the first token), after, ramp,
    until (tokens), snap (bool: wait for the end of the sentence) and live (bool: times the knob of POST /v1/steering/live) -> (body without them, dial); else (body, None)"""
    st = body.get("steering")
    if not isinstance(st, dict) or not _DIAL & set(st):
        return body, None
    d = {"start": st.get("start", "answer"), "live": st.get("live", False), "snap": st.get("snap", False)}
    if d["start"] not in ("answer", "reply") or not isinstance(d["live"], bool) or not isinstance(d["snap"], bool):
        raise ValueError('"steering.start" must be "answer" or "reply", "steering.live" and "steering.snap" true or false')
    for k in ("after", "ramp", "until"):
        d[k] = st.get(k, 0)
        if isinstance(d[k], bool) or not isinstance(d[k], int) or not 0 <= d[k] < 1 << 20:
            raise ValueError('"steering.%s" must be a number of tokens' % k)
    h = st.get("hold", 0.0)
    if isinstance(h, bool) or not isinstance(h, (int, float)) or not abs(h) < 100:
        raise ValueError('"steering.hold" must be a number: the share of the scale that stays behind "until" tokens')
    d["hold"] = float(h)
    if "level" in st:  # a floor instead of a constant push: 0 the level of ordinary text, 1 the concept's own; "scale" is then the most it may add
        v = st["level"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 20:
            raise ValueError('"steering.level" must be a number from 0 to 20')
        if st.get("mode") not in (None, "add"):
            raise ValueError('"steering.level" goes with mode "add"')
        d["level"] = float(v)
    d["avoid"] = st.get("avoid", False)
    if not isinstance(d["avoid"], bool):
        raise ValueError('"steering.avoid" must be true or false')
    if d["avoid"]:  # a ceiling: the concept is taken out as far as it is above "level" (default 0: ordinary text)
        if st.get("mode") not in (None, "add"):
            raise ValueError('"steering.avoid" goes with mode "add"')
        d.setdefault("level", 0.0)
    w = st.get("when")
    if w is not None:  # off until this detector fires, token by token
        w = {"vector": w} if isinstance(w, str) else w
        if not isinstance(w, dict) or not isinstance(w.get("vector"), str) or set(w) - {"vector", "above"}:
            raise ValueError('"steering.when" must be the name of a detector or {"vector": name, "above": level}')
        v = w.get("above")
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) <= 20):
            raise ValueError('"steering.when.above" must be a number from -20 to 20: 0 is ordinary text, 1 the concept')
        if st.get("mode") not in (None, "add"):
            raise ValueError('"steering.when" goes with mode "add"')
        d["when"] = (w["vector"], v)
    d["limit"] = st.get("limit", LIMIT)  # with "when": let go for the rest of the reply behind so many pushed tokens; 0: never
    if isinstance(d["limit"], bool) or not isinstance(d["limit"], int) or not 0 <= d["limit"] < 1 << 20:
        raise ValueError('"steering.limit" must be a number of tokens (0: never let go)')
    r = st.get("rewind", False)  # with "when": an answer in whose first sentence the detector fires is begun again (features/rewind.py)
    if r is not False:
        r = {} if r is True else r
        if not isinstance(r, dict) or set(r) - {"push", "write", "rule", "drop_thinking"}:
            raise ValueError('"steering.rewind" must be true, false or {"push": tokens, "write": text, "rule": text, "drop_thinking": true}')
        text, rule = r.get("write", ""), r.get("rule", "")
        n = r.get("push", 0 if text or rule else PUSH)
        if isinstance(n, bool) or not isinstance(n, int) or not (0 if text or rule else 1) <= n <= 64 or not isinstance(text, str) or len(text) > 200 or not isinstance(rule, str) or len(rule) > 1000 or not isinstance(r.get("drop_thinking", False), bool):
            raise ValueError('"steering.rewind": "push" is a number of tokens from 1 to 64, "write" a text of at most 200 characters, "rule" of at most 1000, "drop_thinking" true or false')
        if "when" not in d:
            raise ValueError('"steering.rewind" needs "steering.when": the detector says where')
        d["rewind"] = {"push": n, "write": text, "rule": rule, "drop_thinking": r.get("drop_thinking", False)}
    st = {k: v for k, v in st.items() if k not in _DIAL}
    if "level" in d:
        st.setdefault("scale", 10.0)
    return dict(body, steering=st), d


def one_card(info, field):
    if info.get("cards", 1) > 1:
        raise ValueError('"steering.%s" needs a server on one card; this one runs on %d. A plain push ("vector" and "scale") works here' % (field, info["cards"]))


def _levels(info, i):
    f = info["vectors"][i]["file"].rsplit(".", 1)[0] + ".floor.json"
    try:
        with open(f) as h:
            c = json.load(h)
        return {**c, "zero": float(c["zero"]), "one": float(c["one"]), "k": float(c["k"]), "mix": [float(x) for x in c["mix"]]}
    except (OSError, ValueError, KeyError, TypeError) as ex:
        raise ValueError('"steering": this needs a calibrated vector (%s: %s)' % (f.rsplit("/", 1)[-1], type(ex).__name__))


def gate_of(info, d):
    """(vector index, threshold, mix) of qe_steer_gate for a dial with "when": from NAME.floor.json of the detector; without "above" its own "gate", else half way to the concept"""
    if "when" not in d:
        return None
    one_card(info, "when")
    name, above = d["when"]
    names = [v["name"] for v in info["vectors"]]
    if name not in names:
        raise ValueError('unknown steering vector "%s" in "when"; loaded: %s' % (name, ", ".join(names) or "(none)"))
    c = _levels(info, names.index(name))
    t = c["gate"] if above is None and "gate" in c else c["zero"] + (0.5 if above is None else above) * (c["one"] - c["zero"])
    if above is None and isinstance(c.get("gate_first"), (int, float)):  # the first token of a text reads differently from those inside it: a threshold of its own
        d["begin"] = {"above": float(c["gate_first"]), "push": 0}
    return names.index(name), float(t), c["mix"]


def floor_of(info, sel, d):
    """The six numbers of qe_steer_floor for a dial with "level", from NAME.floor.json beside the vector (calibrate.py)"""
    if "level" not in d:
        return None
    one_card(info, "level")
    c = _levels(info, sel[0])
    return [c["zero"], c["zero"] + d["level"] * (c["one"] - c["zero"]), c["k"], *c["mix"]]


def resolve_steering(info, body):
    """The request's "steering" field -> (vector index, scale, mode, lo, hi) for Engine.set_steering. Absent / true:
    the server default (-2); false / null: off (-1); "name" or {"vector": name, "scale": s, "mode": "add"|"project",
    "layers": [lo, hi]}: that vector; the scale multiplies the mode's sidecar scale, mode and layers default to the
    sidecar's (the layers to the chosen mode's default range) and the layers must lie in the vector's file. info: the
    engine's steer_info(). Raises ValueError (HTTP 400) for an unknown name or a bad value."""
    if "steering" not in body and isinstance(body.get("ablate"), bool) and info.get("vectors"):
        # "ablate": true / false (the per-request switch of directional-ablation servers): an alias of "steering":
        # true / false (the server default vector / off); "steering" wins when both are given; a server without
        # vectors ignores it (review M2: no new HTTP 400 there)
        body = dict(body, steering=body["ablate"])
    if "steering" not in body:
        return DEFAULT
    if body["steering"] is True:
        if info.get("default") is None:
            raise ValueError('"steering": true, but the server has no default vector%s' % _dropped_note(info, None))
        return DEFAULT
    st = body["steering"]
    if st is False or st is None:
        return OFF
    if isinstance(st, str):
        st = {"vector": st}
    if not isinstance(st, dict):
        raise ValueError('"steering" must be false, a vector name or {"vector": name, "scale": number, '
                         '"mode": "add"|"project", "layers": [lo, hi]}')
    unknown = sorted(set(st) - {"vector", "scale", "mode", "layers"})
    if unknown:
        raise ValueError('"steering": unknown field(s) %s (vector, scale, mode, layers)' % ", ".join(unknown))
    vecs = info["vectors"]
    names = [v["name"] for v in vecs]
    name = st.get("vector")
    if name is None:
        if info["default"] is None:
            raise ValueError('"steering": no default vector; name one of: %s' % (", ".join(names) or "(none loaded)"))
        name = info["default"]
    if name not in names:
        raise ValueError('unknown steering vector "%s"; loaded: %s%s' % (name, ", ".join(names) or "(none)", _dropped_note(info, name)))
    v = vecs[names.index(name)]
    scale = st.get("scale", 1.0)
    try:  # as the engine gets it, in fp32: 1e39 is infinite there, and 10 ** 400 is no float at all
        f = ctypes.c_float(float("nan") if isinstance(scale, bool) or not isinstance(scale, (int, float)) else float(scale)).value
    except OverflowError:
        f = float("inf")
    if f != f or abs(f) == float("inf"):
        raise ValueError('"steering.scale" must be a finite number (32-bit float)')
    mode = st.get("mode")
    if mode is None:
        mi = -1
    elif mode in ("add", "project"):
        mi = 0 if mode == "add" else 1
    else:
        raise ValueError('"steering.mode" must be "add" or "project"')
    lo = hi = -1
    layers = st.get("layers")
    if layers is not None:
        fl = v.get("file_layers", v.get("layers"))
        if (not isinstance(layers, (list, tuple)) or len(layers) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) for x in layers)):
            raise ValueError('"steering.layers" must be [lo, hi] (integers, inclusive)')
        lo, hi = int(layers[0]), int(layers[1])
        if lo > hi or lo < fl[0] or hi > fl[1]:
            raise ValueError('"steering.layers" [%d, %d] not within the layers of vector "%s" (%d..%d)'
                             % (lo, hi, name, fl[0], fl[1]))
    return (names.index(name), float(scale), mi, lo, hi)
