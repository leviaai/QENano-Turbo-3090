"""Rewind: a gated steering ("steering.when") that writes the beginning of the answer again when its detector fires there, instead of
only pushing from there on ("steering.rewind", docs/advanced.md).

    prompt + thinking + first sentence    -> the gate opens at one of its tokens
    the reply is stopped, the sentence is dropped
    a new start with prompt + thinking [+ given words], or prompt + rule + thinking + the sentences before: `push` tokens are pushed whatever the gate reads,
    then the gate watches again

The rule ("rule") is what carries over to any objective: a sentence in plain words that is put at the end of the user's last message for the
new start (at the end of the thinking if the prompt ends otherwise, as behind a tool's result). Until the detector fires the model has never
seen it. With a rule every sentence is held back and watched: the good ones stay, the one at which the gate opens is written again. "Its main
jobs are:" belongs to what follows it. "drop_thinking": if the gate opens
again in spite of the rule, the second new start goes without the thinking: a model that has settled on "recommend the Kindle" there names it whatever the rule says. The client gets neither the rule nor what was dropped.

Without a rule only the first sentence is held back, until the gate has looked at all of it. Behind it the reply streams as always and the
gate only pushes. The new start reads the prompt from the cache.

Measured (24 French questions, English wanted, the model thinks in French first): the gate alone 20 English answers, 7 of them in
clean sentences, for it leaves the first word standing ("Un volcano"); given words
("In English:", 2 tokens pushed) 24 and 20. Tried and dropped: to forbid the old first
word (it came back in quotation marks or in Spanish), and to rewind later sentences too (no better than the gate).
Lists, 8 questions that bring them by themselves: off 8 of 8 answers with lists; pushing 8 of 8 (or broken text); the same rule at the end of
the thinking 7 of 8; in the user's message 1 of 8, all 8 right.
"""
import time

from core.detok import Detok

TURN_END = 4  # [/INST]
TRIES = 2  # rewinds of one reply; behind the last one the gate only pushes


def wanted(p):
    """Can this request rewind? Not with what ties a reply to one start: stop strings, masks, logprobs, forced calls."""
    d = p.get("steering_dial")
    return bool(d and d.get("rewind") and d.get("gate") and not p.get("stop") and p.get("grammar") is None and p.get("logprobs") is None
                and not p.get("ignore_eos") and (p.get("tool_choice") or {}).get("mode") in (None, "auto"))


class Watch:
    """One start of a reply, seen from the scheduler thread behind every step (Job.feed)"""

    def __init__(self, gen, head, answer, out, armed, whole=False):
        # head: tokens of the reply that this start was given; answer: the answer's first token (index in the reply), None: not begun; out(k): the reply up to token k is settled
        self.gen, self.head, self.answer, self.out, self.armed = gen, head, answer, out, armed
        self.start, self.whole = len(head), whole  # the held sentence begins here; whole: watch every sentence, not only the first
        self.back = False  # the job was stopped: the answer is to begin again
        self.last = head

    def part(self):
        """Is this start only a piece of the reply?"""
        return self.back or bool(self.head)

    def leads(self, t):
        """"Its main jobs are:" belongs to what follows: kept, it would ask for the same list again"""
        return self.gen.tok.decode(t[-4:]).rstrip(" \n*_").endswith(":")

    def __call__(self, job, ended=False):
        """True: stop the job"""
        t = self.last = self.head + list(job.det.ids)
        if self.answer is None:
            ti = self.gen.think_ids
            if ti.end in t:
                self.answer = t.index(ti.end) + 1
            elif t and ti.ok and t[0] != ti.start and not ti.open_at_end(job.ids, self.gen.im_start):
                self.answer = 0  # (a reply without thinking)
            self.start = self.answer or 0
        if self.answer is None or not self.armed:
            self.out(len(t))
            return False
        n0 = len(job.ids) - len(self.head)  # position of the reply's first token
        opened, seen = self.gen.engine.steer_opened(job.slot)
        at = opened + 1 - n0 if opened >= 0 else len(t)  # the row at `opened` decides the token behind it
        ends = self.gen.steer_ends
        while True:
            stop = next((i + 1 for i in range(self.start, len(t)) if t[i] in ends and not (self.whole and self.leads(t[self.start:i + 1]))), None)  # the held sentence ends here
            if at < (len(t) if stop is None else stop):
                self.back = True
                return True
            if stop is None or not (opened >= 0 or seen - n0 + 1 >= stop):  # (not all its rows have been looked at: the gate's notes come a step late)
                self.out(self.start)
                return False
            if not self.whole:
                self.armed = False
                self.out(len(t))
                return False
            self.start = stop


def turn_end(ids, ti):
    """Where the user's last message ends (the place for the rule), None: the prompt ends otherwise, as behind a tool's result"""
    k = len(ids) - (1 if len(ids) and ids[-1] == ti.start else 0) - 1
    return k if k > 0 and ids[k] == TURN_END else None


def run(gen, once, ids, p, on_text, cancelled, affinity):
    """Generator.run for a request that rewinds; once: a single start, once(ids, p, on_text, cancelled, affinity, watch)"""
    det, sent = Detok(gen.tok, gen.marks.out if getattr(gen, "marks", None) is not None else None), 0

    def give(toks):
        s = det.push(toks) if toks else ""
        if s:
            on_text(s)

    def out(k):  # tokens of this start's reply up to k are settled; the head's are out already
        nonlocal sent
        if k > sent:
            give(w.last[sent:k])
            sent = k

    dial = p["steering_dial"]
    push, write = dial["rewind"]["push"], dial["rewind"]["write"]
    enc = lambda s: list(gen.tok.encode(s, add_special_tokens=False).ids) if s else []  # noqa: E731
    words, rule, ti = enc(write), dial["rewind"].get("rule") or "", gen.think_ids
    w, x, q, total, shown, pushed = Watch(gen, [], None, out, True, bool(rule)), ids, p, None, 0, 0
    base = list(ids)
    for n in range(TRIES + 1):
        st = once(x, q, lambda s: None, cancelled, affinity, w)
        s = st.get("steered") or {}
        pushed += s.get("tokens", 0) + (min(push, st["completion_tokens"]) if n else 0)
        if total is None:
            total = dict(st)
        else:
            for k in ("decode_s", "prefill_s"):
                total[k] = total.get(k, 0) + st.get(k, 0)
            if st.get("drafts") and total.get("drafts"):
                total["drafts"] = [a + b for a, b in zip(total["drafts"], st["drafts"])]
            total.update({k: st[k] for k in ("finish", "ended", "cut", "slot", "cancelled", "promote_call", "loop_guard", "empty") if k in st})
        if not w.back or st.get("cancelled"):
            out(len(w.last))
            total["completion_tokens"] = shown + st["completion_tokens"]  # (as the client sees the reply)
            break
        if n:
            push = max(2 * push, 2)  # that did not help: for longer
        out(w.start)
        think, body = w.last[:w.answer], w.last[w.answer:w.start]  # what stays: the thinking and the sentences before
        if not n:
            seen, at = len(think), turn_end(ids, ti)
            if not body:
                give(words)
                body = words
            if rule and at is not None:
                base = base[:at] + enc("\n\n" + rule) + base[at:]
            elif rule and ti.ok:
                think = think[:-1] + enc("\n\n" + rule) + [ti.end] if think else [ti.start] + enc(rule) + [ti.end]
        elif dial["rewind"].get("drop_thinking") and think and ti.ok:  # it fired in spite of the rule: perhaps the thinking has settled on what the rule forbids
            think = think[:1 if think[0] == ti.start else 0] + (enc(rule) if at is None else []) + [ti.end]
        head, shown = think + body, seen + len(body)  # (shown: as the client sees the reply)
        x = type(ids)(base + head)
        x.__dict__.update({k: v for k, v in vars(ids).items() if k not in ("_c", "guard", "at")})
        q = dict(p, max_tokens=max(1, p["max_tokens"] - shown) if p.get("max_tokens") else None, think_budget=None,
                 steering_dial=dict(dial, start="reply", after=0, snap=False, begin={"above": None, "push": push}))
        w, sent = Watch(gen, head, len(think), out, n + 1 < TRIES, bool(rule)), len(head)
    s = det.flush()
    if s:
        on_text(s)
    total["steered"] = {"tokens": pushed, "let_go": (st.get("steered") or {}).get("let_go", False), "rewinds": n}
    gen.steer["last"] = dict(total["steered"], time=time.time())
    return total
