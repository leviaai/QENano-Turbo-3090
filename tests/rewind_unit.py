"""Rewind (server/features/rewind.py) without an engine: python3 tests/rewind_unit.py"""
import os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from features import rewind  # noqa: E402

W = ["<end>", ".", "a", "b", "FR", "ok", "Say", "c"]
END, DOT, A, B, FR, OK, SAY, C = range(8)


class Tok:
    def encode(self, s, add_special_tokens=False):
        return types.SimpleNamespace(ids=[W.index(x) for x in s.split()])

    def decode(self, t):
        return " ".join(W[i] for i in t)


class Det:  # (the real one needs a tokenizer)
    def __init__(self, *a): pass
    def push(self, t): return "".join(W[i] + " " for i in t)
    def flush(self): return ""


rewind.Detok = Det


def play(starts, write="", note="", think=True, step=2, late=1, limit=None, ids=(7, 7, 7), drop=False):
    """starts: the tokens of every start; the gate opens at the row that decides an FR. -> (text, stats, what each start was given)"""
    seen, state, texts = [], {}, []
    gen = types.SimpleNamespace(tok=Tok(), steer={}, steer_ends={DOT}, im_start=-1, engine=types.SimpleNamespace(steer_opened=lambda slot: state["o"]),
                                think_ids=types.SimpleNamespace(end=END, start=99, ok=True, open_at_end=lambda ids, im: think and len(ids) == 3))

    def once(ids, p, on_text, cancelled, aff, watch):
        seen.append((list(ids)[3:], p["steering_dial"].get("begin"), p.get("max_tokens")))
        t, job = starts[len(seen) - 1], types.SimpleNamespace(ids=list(ids), slot=0, det=types.SimpleNamespace(ids=[]))
        n = 0
        while True:
            n = min(n + step, len(t))
            job.det.ids = t[:n]
            got = len(t) if n == len(t) else max(n - late, 0)  # tokens whose rows have been looked at
            on = 0 if len(ids) > 3 or not think else t.index(END) + 1 if END in t else 99
            hit = next((i for i in range(on, got) if t[i] == FR and i >= (p["steering_dial"].get("begin") or {}).get("push", 0)), None)
            state["o"] = (-1 if hit is None else len(ids) + hit - 1, len(ids) + got - 1 if got > on else -1)
            if watch(job, n == len(t)) or n == len(t):
                return {"completion_tokens": n, "finish": "stop", "decode_s": 1.0, "steered": {"tokens": int(hit is not None), "let_go": False}}
    p = {"max_tokens": limit, "steering_dial": {"gate": (0, 1.0, [1, 0, 0]), "start": "answer", "rewind": {"push": 2, "write": write, "rule": note, "drop_thinking": drop}}}
    assert rewind.wanted(p) and not rewind.wanted(dict(p, stop=["x"])) and not rewind.wanted({}) and not rewind.wanted(dict(p, logprobs=1))
    st = rewind.run(gen, once, Ids(ids), p, texts.append, None, 0)
    return "".join(texts), st, seen


class Ids(list):
    pass


def main():
    ti = types.SimpleNamespace(start=99)
    assert [rewind.turn_end(x, ti) for x in ([1, 2, 4], [1, 2, 4, 99], [1, 2, 9, 99], [4], [])] == [2, 2, None, None, None]
    for step in (1, 2, 3, 7):
        for late in (0, 1, 2):
            k = dict(step=step, late=late)
            s, st, seen = play([[A, END, A, B, DOT, C, C, DOT]], **k)
            assert s == "a <end> a b . c c . " and st["steered"]["rewinds"] == 0 and st["completion_tokens"] == 8 and len(seen) == 1, (s, st)
            # fires in the first sentence: it is written again, the thinking stays
            s, st, seen = play([[A, END, C, FR, C, DOT, C, C], [OK, OK, DOT, C]], limit=50, **k)
            assert s == "a <end> ok ok . c " and st["steered"]["rewinds"] == 1 and st["completion_tokens"] == 6, (s, st, k)
            assert seen[1] == ([A, END], {"above": None, "push": 2}, 48), seen
            # in a later one: only the gate's own push
            s, st, seen = play([[A, END, A, B, DOT, C, FR, C, DOT]], **k)
            assert s == "a <end> a b . c FR c . " and len(seen) == 1 and st["steered"] == {"tokens": 1, "let_go": False, "rewinds": 0}, (s, st)
            # given words; at the first token
            s, st, seen = play([[A, END, FR, C, C, DOT], [OK, DOT]], write="Say", **k)
            assert s == "a <end> Say ok . " and seen[1][0] == [A, END, SAY] and st["completion_tokens"] == 5, (s, st, seen)
            # that did not help: pushed for longer the next time, then the reply stays as it is, whole
            s, st, seen = play([[A, END, FR, C, DOT], [B, B, FR, DOT, C], [C, C, C, C, FR, DOT]], write="Say", **k)
            assert s == "a <end> Say c c c c FR . " and st["completion_tokens"] == 9 and st["steered"]["rewinds"] == 2, (s, st)
            assert [x[1] and x[1]["push"] for x in seen] == [None, 2, 4], seen
            # a rule at the end of the thinking: the model reads it, the client does not get it
            s, st, seen = play([[A, END, FR, C, DOT], [OK, DOT, C]], note="b", limit=50, **k)
            assert s == "a <end> ok . c " and seen[1] == ([A, B, END], {"above": None, "push": 2}, 48) and st["completion_tokens"] == 5, (s, st, seen)
            s, st, seen = play([[A, END, FR, DOT], [B, B, FR, DOT], [C, C, C, C, DOT]], note="b", write="Say", drop=True, **k)
            assert s == "a <end> Say c c c c . " and seen[2][0] == [B, END, SAY] and st["completion_tokens"] == 8, (s, st, seen)
            # with a rule a later sentence is written again, too, and what stood before it stays; words belong at the beginning only
            s, st, seen = play([[A, END, OK, DOT, B, FR, C, DOT], [C, DOT]], note="b", write="Say", limit=50, **k)
            assert s == "a <end> ok . c . " and seen[1][0] == [A, B, END, OK, DOT] and seen[1][2] == 46 and st["completion_tokens"] == 6, (s, st, seen)
            # behind a user's message the rule goes to its end, in front of the thinking
            s, st, seen = play([[A, END, OK, DOT, FR, C, DOT], [C, DOT]], note="b", limit=50, ids=(7, 7, rewind.TURN_END), **k)
            assert s == "a <end> ok . c . " and seen[1][0] == [rewind.TURN_END, A, END, OK, DOT] and st["completion_tokens"] == 6, (s, st, seen)
            s, st, seen = play([[A, A, A]], **k)  # ends inside the thinking
            assert s == "a a a ", s
    s, st, seen = play([[FR, B, DOT], [OK, DOT]], note="b", think=False)
    assert s == "ok . " and seen[1][0] == [99, B, END], (s, seen)
    s, st, seen = play([[FR, B, DOT], [OK]], think=False)  # a reply without thinking
    assert s == "ok ", s
    print("rewind: ok")


main()
