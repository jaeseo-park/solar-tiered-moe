"""Run GPU jobs strictly one after another (never two at once); each line of the job file: NAME<TAB>ENV(k=v;k=v or -)<TAB>command.
usage: jobq.py jobs.txt [NAME ...]   (only the named jobs; logs/queue_<NAME>.log per job; a summary line per job on stdout)"""
import os, shlex, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from procjob import kill_children_on_exit


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        jobs = [ln.rstrip("\n").split("\t") for ln in f if ln.strip() and not ln.startswith("#")]
    sel = set(sys.argv[2:])
    if sel:
        jobs = [j for j in jobs if j[0] in sel]
    for name, envs, cmd in jobs:
        env = dict(os.environ)
        if envs != "-":
            for kv in envs.split(";"):
                k, v = kv.split("=", 1)
                env[k] = v
        log = os.path.join(ROOT, "logs", f"queue_{name}.log")
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {cmd}", flush=True)
        with open(log, "w", encoding="utf-8") as lf:
            r = subprocess.run(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        with open(log, encoding="utf-8", errors="replace") as lf:
            tail = lf.read().splitlines()[-3:]
        print(f"[{time.strftime('%H:%M:%S')}] {name}: exit {r.returncode} in {time.time() - t0:.0f} s | " + " | ".join(tail), flush=True)
        time.sleep(3)


if __name__ == "__main__":
    kill_children_on_exit()
    main()
