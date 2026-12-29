"""The steering dial of a request (server/features/steering.py: split_dial, floor_of), without an engine: python3 tests/steering_dial_unit.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from features.steering import floor_of, resolve_steering, split_dial  # noqa: E402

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
    for st in ({"after": -1}, {"after": 1.5}, {"after": True}, {"start": "x"}, {"live": 1}, {"snap": "yes"}, {"hold": "a"}, {"hold": 1e9}, {"level": -1}, {"level": 21}, {"level": True}, {"level": 1, "mode": "project"}):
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
    print("steering dial: ok")


if __name__ == "__main__":
    main()
