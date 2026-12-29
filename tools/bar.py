#!/usr/bin/env python3
"""bar.py COMMAND...    runs a full-screen program and keeps the last line of the terminal for the state of the engine: which finetune, which steering, and a sign while a reply is being steered.
Without a terminal, with less than 10 lines or with NANOCODE_BAR=0 the command runs as it is."""
import fcntl, json, os, pty, select, signal, struct, sys, termios, threading, time, tty, urllib.request
URL = os.environ.get("QENANO_URL", "http://127.0.0.1:18081")


def text(s, tune):
    """(line, SGR colours)"""
    tail = f"   finetune: {tune}   change: nanocode settings "
    if s is None:
        return " ✕ the engine does not answer" + tail, "97;41"
    c, last = s["steering"], s.get("last_reply") or {}
    if not c:
        return " ◇ steering off" + tail, "37;100"
    if not c["auto"]:
        return f" ◆ {c['name']}: on in every answer" + tail, "30;43"
    if s["pushing"]:
        return f" ◆ {c['name']}: STEERING NOW" + tail, "30;43"
    n = last.get("tokens", 0)
    if last.get("let_go"):
        return f" ○ {c['name']}: auto (last reply: steered {n} tokens, then let go)" + tail, "30;46"
    return f" ◇ {c['name']}: auto, watching" + (f" (last reply: {n} tokens steered)" if n else " (last reply: not steered)" if last else "") + tail, "37;100"


def main(cmd, tune):
    size = lambda: struct.unpack("HHHH", fcntl.ioctl(1, termios.TIOCGWINSZ, b"\0" * 8))
    if os.environ.get("NANOCODE_BAR") == "0" or not (os.isatty(0) and os.isatty(1)) or size()[0] < 10:
        os.execvp(cmd[0], cmd)
    state, dirty = [None], [True]

    def poll():
        while True:
            try:
                n = json.load(urllib.request.urlopen(URL + "/v1/steering/state", timeout=2))
            except (OSError, ValueError):
                n = None
            if n != state[0]:
                state[0], dirty[0] = n, True
            time.sleep(0.25)

    pid, fd = pty.fork()
    if pid == 0:
        time.sleep(0.05)                                   # the parent sets the size first
        os.execvp(cmd[0], cmd)
    old = termios.tcgetattr(0)
    threading.Thread(target=poll, daemon=True).start()
    r, w = os.pipe()
    os.set_blocking(w, False)
    signal.signal(signal.SIGWINCH, lambda *_: None)
    signal.set_wakeup_fd(w)

    def put(b):
        while b:
            b = b[os.write(1, b):]

    def fit():
        rows, cols, x, y = size()
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", max(rows - 1, 2), cols, x, y))
        put(b"\0337\033[1;%dr\0338" % max(rows - 1, 2))        # what scrolls stays above the bar
        dirty[0] = True

    def draw():
        rows, cols = size()[:2]
        t, sgr = text(state[0], tune)
        put(f"\0337\033[{rows};1H\033[0;{sgr}m{t[:cols - 1]:<{cols - 1}}\033[0m\0338".encode())
        dirty[0] = False

    code, quiet, drawn = 0, time.monotonic(), 0.0
    try:
        tty.setraw(0)
        fit()
        while True:
            ready = select.select([0, fd, r], [], [], 0.04)[0]
            if r in ready:
                os.read(r, 4096)
                fit()
            if 0 in ready:
                b = os.read(0, 65536)
                while b:
                    b = b[os.write(fd, b):]
            if fd in ready:
                try:
                    b = os.read(fd, 65536)
                except OSError:
                    b = b""
                if not b:
                    break
                put(b)
                quiet = time.monotonic()
                dirty[0] = True                            # the program may have cleared the screen
            now = time.monotonic()
            if dirty[0] and fd not in ready and now - quiet > 0.03 and now - drawn > 0.1:   # never inside an escape sequence of the program
                draw()
                drawn = now
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    finally:
        rows = size()[0]
        termios.tcsetattr(0, termios.TCSADRAIN, old)
        put(b"\0337\033[r\033[%d;1H\033[2K\0338" % rows)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(sys.argv[2:], sys.argv[1]))
