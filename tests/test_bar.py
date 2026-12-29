"""the lines of tools/bar.py for every state of the engine"""
import importlib.util, os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); s = importlib.util.spec_from_file_location("bar", R + "/tools/bar.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
a = {"name": "avoid-french", "auto": True}; t = lambda *x: m.text(*x)[0]
assert "does not answer" in t(None, "base")
assert "steering off" in t({"steering": None, "pushing": False}, "base")
assert "every answer" in t({"steering": {"name": "cats", "auto": False}, "pushing": False}, "base")
assert "STEERING NOW" in t({"steering": a, "pushing": True}, "base")
assert "watching" in t({"steering": a, "pushing": False}, "base") and "7 tokens steered" in t({"steering": a, "pushing": False, "last_reply": {"tokens": 7, "let_go": False}}, "base")
assert "let go" in t({"steering": a, "pushing": False, "last_reply": {"tokens": 24, "let_go": True}}, "mine") and "mine" in t({"steering": a, "pushing": False}, "mine")
print("bar: ok")
