"""Foreground wait for a job started by jobq.py in another process: returns when the queue output file has an 'exit' line for
every named job, or after a time limit (so one call stays under the tool's foreground limit; call again to keep waiting).
usage: waitjob.py QUEUE_OUT LIMIT_S NAME [NAME ...]   prints the last progress line of each job's log while waiting"""
import os, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def done(path, names):
    try:
        txt = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return False
    return all(f"] {n}: exit" in txt for n in names)


def last_line(name):
    p = os.path.join(ROOT, "logs", f"queue_{name}.log")
    try:
        lines = [x for x in open(p, encoding="utf-8", errors="replace").read().splitlines() if x.strip()]
        return lines[-1][:160] if lines else "-"
    except OSError:
        return "-"


def main():
    path, limit, names = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    t0 = time.time()
    last = 0.0
    while time.time() - t0 < limit:
        if done(path, names):
            print("done:", " | ".join(l for l in open(path, encoding="utf-8", errors="replace").read().splitlines() if "exit" in l)[-600:])
            return 0
        if time.time() - last > 120:
            last = time.time()
            print(time.strftime("%H:%M:%S"), " || ".join(f"{n}: {last_line(n)}" for n in names), flush=True)
        time.sleep(5)
    print("still running after", limit, "s")
    return 1


if __name__ == "__main__":
    sys.exit(main())
