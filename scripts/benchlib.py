"""Shared measurement helpers: system monitor (VRAM / RAM / NVMe reads) sampled every 100 ms."""
import subprocess, threading, time, bisect
import psutil


class Monitor:
    """Samples GPU memory used (nvidia-smi stream), system RAM used, a process' working set / private bytes,
    and cumulative PhysicalDrive0 read bytes."""

    def __init__(self, pid=None, interval_ms=100):
        self.pid = pid
        self.interval = interval_ms / 1000.0
        self.t, self.gpu, self.ram_used, self.ws, self.priv, self.disk = [], [], [], [], [], []
        self._gpu_last = 0
        self._stop = False
        self._smi = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", f"-lms={interval_ms}"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._read_smi, daemon=True).start()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def set_pid(self, pid):
        self.pid = pid

    def _read_smi(self):
        for line in self._smi.stdout:
            try:
                self._gpu_last = int(line.strip())
            except ValueError:
                pass
            if self._stop:
                break

    def _loop(self):
        proc = None
        while not self._stop:
            now = time.perf_counter()
            vm = psutil.virtual_memory()
            ws = priv = 0
            if self.pid:
                try:
                    if proc is None or proc.pid != self.pid:
                        proc = psutil.Process(self.pid)
                    mi = proc.memory_info()
                    ws, priv = mi.rss, getattr(mi, "private", mi.vms)
                except Exception:
                    proc = None
            d = psutil.disk_io_counters(perdisk=True).get("PhysicalDrive0")
            self.t.append(now); self.gpu.append(self._gpu_last); self.ram_used.append(vm.total - vm.available)
            self.ws.append(ws); self.priv.append(priv); self.disk.append(d.read_bytes if d else 0)
            time.sleep(self.interval)

    def disk_now(self):
        d = psutil.disk_io_counters(perdisk=True).get("PhysicalDrive0")
        return d.read_bytes if d else 0

    def window(self, t0, t1):
        """peaks inside [t0, t1]"""
        i0 = bisect.bisect_left(self.t, t0); i1 = bisect.bisect_right(self.t, t1)
        if i1 <= i0:
            i0, i1 = max(0, i0 - 1), min(len(self.t), i0 + 1)
        sl = slice(i0, i1)
        return {"gpu_mib_peak": max(self.gpu[sl] or [0]), "ram_used_gib_peak": max(self.ram_used[sl] or [0]) / 2**30,
                "proc_ws_gib_peak": max(self.ws[sl] or [0]) / 2**30, "proc_private_gib_peak": max(self.priv[sl] or [0]) / 2**30}

    def stop(self):
        self._stop = True
        try:
            self._smi.kill()
        except Exception:
            pass
