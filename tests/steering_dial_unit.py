"""The steering dial of a request (server/features/steering.py: split_dial, floor_of), without an engine: python3 tests/steering_dial_unit.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from features.steering import LIMIT, check, floor_of, gate_of, with_default, resolve_steering, split_dial  # noqa: E402

INFO = {"default": None, "vectors": [{"name": "v", "mode": "add", "layers": [29, 29], "file_layers": [29, 29], "file": ""}]}


def bad(st):
    try:
        split_dial({"steering": st})
    except ValueError:
        return True
    return False


def main():
    for st in (False, "v", {"vector": "v", "scale": 3}):  # no dial: the body as it is
        b = {"steering": st}
        assert split_dial(b) == (b, None)
    assert split_dial({}) == ({}, None)
    b, d = split_dial({"steering": {"vector": "v", "scale": 5, "after": 25, "snap": True, "until": 12, "hold": 0.6}})
    assert b == {"steering": {"vector": "v", "scale": 5}} and (d["start"], d["after"], d["until"], d["snap"], d["hold"], d["live"], d["ramp"]) == ("answer", 25, 12, True, 0.6, False, 0)
    assert resolve_steering(INFO, b)[:2] == (0, 5.0) and floor_of(INFO, (0, 5.0, -1, -1, -1), d) is None
    for st in ({"after": -1}, {"after": 1.5}, {"after": True}, {"start": "x"}, {"live": 1}, {"snap": "yes"}, {"hold": "a"}, {"hold": 1e9}, {"level": -1}, {"level": 21}, {"level": True}, {"level": 1, "mode": "project"}, {"avoid": 1}, {"avoid": True, "mode": "project"}, {"when": 3}, {"when": {"above": 1}}, {"when": {"vector": "g", "x": 1}}, {"when": {"vector": "g", "above": "a"}}):
        assert bad(dict(st, vector="v")), st
    b, d = split_dial({"steering": {"vector": "v", "level": 2}})
    assert b["steering"] == {"vector": "v", "scale": 10.0} and d["level"] == 2
    with tempfile.TemporaryDirectory() as t:
        INFO["vectors"][0]["file"] = t + "/v.gguf"
        try:
            floor_of(INFO, (0, 1, -1, -1, -1), d)
            raise AssertionError("no calibration: refused")
        except ValueError:
            pass
        with open(t + "/v.floor.json", "w") as f:
            json.dump({"zero": -10.0, "one": 5.0, "k": 0.5, "mix": [1, 2, 3]}, f)
        assert floor_of(INFO, (0, 1, -1, -1, -1), d) == [-10.0, 20.0, 0.5, 1, 2, 3]
        info = {"default": None, "vectors": [INFO["vectors"][0], {"name": "g", "file": t + "/g.gguf"}]}
        for st in ({"vector": "v", "when": "g", "scale": -4}, {"vector": "v", "level": 2}, {"vector": "v", "avoid": True}):   # needs one card: a reason, not a failure in the middle of the reply
            try:
                check(dict(info, cards=2), st)
                raise AssertionError("two cards: refused")
            except ValueError as ex:
                assert "one card" in str(ex)
        check(dict(info, cards=2), {"vector": "v", "scale": 3, "after": 5})
        _, d = split_dial({"steering": {"vector": "v", "avoid": True, "when": "g"}})
        assert d["avoid"] and d["level"] == 0 and floor_of(info, (0, 1, -1, -1, -1), d)[:2] == [-10.0, -10.0]
        for c, w, want in (({"zero": 0, "one": 8, "k": 1, "mix": [1, 0, 0], "gate": 3}, "g", 3), ({"zero": 0, "one": 8, "k": 1, "mix": [1, 0, 0]}, "g", 4), ({"zero": 0, "one": 8, "k": 1, "mix": [1, 0, 0], "gate": 3}, {"vector": "g", "above": 2}, 16)):
            json.dump(c, open(t + "/g.floor.json", "w"))
            assert gate_of(info, split_dial({"steering": {"vector": "v", "when": w}})[1]) == (1, want, [1, 0, 0])
        try:
            gate_of(info, {"when": ("nobody", None)})
            raise AssertionError("an unknown detector: refused")
        except ValueError:
            pass
    assert split_dial({"steering": {"vector": "v", "when": "g"}})[1]["limit"] == LIMIT > 0 and split_dial({"steering": {"vector": "v", "when": "g", "limit": 0}})[1]["limit"] == 0
    for x in (-1, True, 2.5):
        try:
            split_dial({"steering": {"vector": "v", "when": "g", "limit": x}})
            raise AssertionError("a wrong limit: refused")
        except ValueError:
            pass
    b = {"messages": []}
    assert with_default({}, b) is b and with_default({"runtime": {"vector": "v"}}, b)["steering"] == {"vector": "v"} and with_default({"runtime": "v"}, {"steering": False}) == {"steering": False}
    print("steering dial: ok")


if __name__ == "__main__":
    main()
