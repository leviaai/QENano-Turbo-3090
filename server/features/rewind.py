"""Rewind: a gated steering ("steering.when") that writes the beginning of the answer again when its detector fires there, instead of
only pushing from there on ("steering.rewind", docs/advanced.md).

    prompt + thinking + first sentence    -> the gate opens at one of its tokens
    the reply is stopped, the sentence is dropped
    a new start with prompt + thinking [+ given words]: `push` tokens are pushed whatever the gate reads, then the gate watches again

The client sees none of it: the first sentence is held back until the gate has looked at all of it. Behind it the reply streams as always
and the gate only pushes. The new start reads the prompt from the cache.

Measured (24 French questions, English wanted, the model thinks in French first): the gate alone 20 English answers, 7 of them in
clean sentences, for it leaves the first word standing ("Un volcano"); given words
("In English:", 2 tokens pushed) 24 and 20. Tried and dropped: to forbid the old first
word (it came back in quotation marks or in Spanish), and to rewind later sentences too (no better than the gate).
"""
import time

from core.detok import Detok

TRIES = 2  # rewinds of one reply; behind the last one the gate only pushes


def wanted(p):
    """Can this request rewind? Not with what ties a reply to one start: stop strings, masks, logprobs, forced calls."""
    d = p.get("steering_dial")
    return bool(d and d.get("rewind") and d.get("gate") and not p.get("stop") and p.get("grammar") is None and p.get("logprobs") is None
                and not p.get("ignore_eos") and (p.get("tool_choice") or {}).get("mode") in (None, "auto"))


class Watch:
    """One start of a reply, seen from the scheduler thread behind every step (Job.feed)"""

    def __init__(self, gen, head, answer, out, armed):
        # head: tokens of the reply that this start was given; answer: the answer's first token (index in the reply), None: not begun
        self.gen, self.head, self.answer, self.out, self.armed = gen, head, answer, out, armed
        self.back = False  # the job was stopped: the answer is to begin again
        self.last = head

    def part(self):
        """Is this start only a piece of the reply?"""
        return self.back or bool(self.head)

    def __call__(self, job, ended=False):
        """True: stop the job"""
        t = self.last = self.head + list(job.det.ids)
        if self.answer is None:
            ti = self.gen.think_ids
            if ti.end in t:
                self.answer = t.index(ti.end) + 1
            elif t and ti.ok and t[0] != ti.start and not ti.open_at_end(job.ids, self.gen.im_start):
                self.answer = 0  # (a reply without thinking)
        if self.answer is None or not self.armed:
            self.out(t)
            return False
        n0 = len(job.ids) - len(self.head)  # position of the reply's first token
        opened, seen = self.gen.engine.steer_opened(job.slot)
        at = opened + 1 - n0 if opened >= 0 else len(t)  # the row at `opened` decides the token behind it
        ends = self.gen.steer_ends
        stop = next((i + 1 for i in range(max(self.answer, len(self.head)), len(t)) if t[i] in ends), None)  # the first sentence ends here
        if at < (len(t) if stop is None else stop):
            self.back = True
            return True
        if stop is not None and (opened >= 0 or seen - n0 + 1 >= stop):  # (all its rows have been looked at; the gate's notes come a step late)
            self.armed = False
            self.out(t)
        else:
            self.out(t[:self.answer])
        return False


def run(gen, once, ids, p, on_text, cancelled, affinity):
    """Generator.run for a request that rewinds; once: a single start, once(ids, p, on_text, cancelled, affinity, watch)"""
    det, given = Detok(gen.tok, gen.marks.out if getattr(gen, "marks", None) is not None else None), []

    def out(toks):  # the reply up to here is settled
        new = toks[len(given):]
        if new:
            given.extend(new)
            s = det.push(new)
            if s:
                on_text(s)

    dial = p["steering_dial"]
    push, write = dial["rewind"]["push"], dial["rewind"]["write"]
    words = list(gen.tok.encode(write, add_special_tokens=False).ids) if write else []
    w, x, q, total, lost, pushed = Watch(gen, [], None, out, True), ids, p, None, 0, 0
    for n in range(TRIES + 1):
        st = once(x, q, lambda s: None, cancelled, affinity, w)
        s = st.get("steered") or {}
        pushed += s.get("tokens", 0) + (min(push, st["completion_tokens"]) if n else 0)
        if total is None:
            total = dict(st)
        else:
            for k in ("completion_tokens", "decode_s", "prefill_s"):
                total[k] = total.get(k, 0) + st.get(k, 0)
            if st.get("drafts") and total.get("drafts"):
                total["drafts"] = [a + b for a, b in zip(total["drafts"], st["drafts"])]
            total.update({k: st[k] for k in ("finish", "ended", "cut", "slot", "cancelled", "promote_call", "loop_guard", "empty") if k in st})
        if not w.back or st.get("cancelled"):
            out(w.last)
            break
        if n:
            push = max(2 * push, 2)  # that did not help: for longer
        think = w.last[:w.answer]
        lost += len(w.last) - w.answer - len(words)  # (what the client gets, less what the starts made)
        out(think)
        head = think + words
        x = type(ids)(list(ids) + head)
        x.__dict__.update({k: v for k, v in vars(ids).items() if k not in ("_c", "guard", "at")})
        q = dict(p, max_tokens=max(1, p["max_tokens"] - len(head)) if p.get("max_tokens") else None, think_budget=None,
                 steering_dial=dict(dial, start="reply", after=0, snap=False, begin={"above": None, "push": push}))
        w = Watch(gen, head, w.answer, out, n + 1 < TRIES)
    s = det.flush()
    if s:
        on_text(s)
    total["completion_tokens"] -= lost  # (as the client sees the reply)
    total["steered"] = {"tokens": pushed, "let_go": (st.get("steered") or {}).get("let_go", False), "rewinds": n}
    gen.steer["last"] = dict(total["steered"], time=time.time())
    return total
