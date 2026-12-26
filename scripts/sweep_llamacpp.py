"""Tuning sweep for the llama.cpp baseline (prompt 0, 64 tokens, cold + warm)."""
import subprocess, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
BASE = ["-c", "4096", "-fa", "on"]
CONFIGS = [
    ("t01_fit_auto", [], BASE + ["--moe-cache-fit"]),
    ("t02_fit_dio1", ["LLAMA_MOE_CACHE_DIRECT_IO=1"], BASE + ["--moe-cache-fit"]),
    ("t03_fit_dio0", ["LLAMA_MOE_CACHE_DIRECT_IO=0"], BASE + ["--moe-cache-fit"]),
    ("t04_fit_c2048_q8kv", [], ["-c", "2048", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--moe-cache-fit"]),
    ("t05_fit_cpushare30", [], BASE + ["--moe-cache-fit", "--moe-cache-cpu-share", "0.3"]),
    ("t06_cmoe_nocache_t10", [], BASE + ["-cmoe", "-t", "10"]),
    ("t07_cmoe_nocache_t6", [], BASE + ["-cmoe", "-t", "6"]),
    # round 2: -cmoe (page-cache experts on the CPU) + a VRAM cache of hot experts, thread counts
    ("t08_cmoe_cache900_share90", ["LLAMA_MOE_CACHE_DIRECT_IO=0"],
     BASE + ["-cmoe", "-t", "10", "-lm", "mmap", "--moe-cache-mib", "900", "--moe-cache-cpu-share", "0.9"]),
    ("t09_cmoe_cache900_share50", ["LLAMA_MOE_CACHE_DIRECT_IO=0"],
     BASE + ["-cmoe", "-t", "10", "-lm", "mmap", "--moe-cache-mib", "900", "--moe-cache-cpu-share", "0.5"]),
    ("t10_cmoe_t8", [], BASE + ["-cmoe", "-t", "8"]),
    ("t11_cmoe_t16", [], BASE + ["-cmoe", "-t", "16"]),
    ("t12_cmoe_c2048q8_cache1500_share90", ["LLAMA_MOE_CACHE_DIRECT_IO=0"],
     ["-c", "2048", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-cmoe", "-t", "10", "-lm", "mmap",
      "--moe-cache-mib", "1500", "--moe-cache-cpu-share", "0.9"]),
    # round 3: around the t12 optimum - threads, VRAM cache size, CPU share, KV precision
    ("t13_t16_cache1500_share90", ["LLAMA_MOE_CACHE_DIRECT_IO=0"],
     ["-c", "2048", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-cmoe", "-t", "16", "-lm", "mmap",
      "--moe-cache-mib", "1500", "--moe-cache-cpu-share", "0.9"]),
    ("t14_t16_cache2000_share90", ["LLAMA_MOE_CACHE_DIRECT_IO=0"],
     ["-c", "2048", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-cmoe", "-t", "16", "-lm", "mmap",
      "--moe-cache-mib", "2000", "--moe-cache-cpu-share", "0.9"]),
    ("t15_t16_cache1500_share100", ["LLAMA_MOE_CACHE_DIRECT_IO=0"],
     ["-c", "2048", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-cmoe", "-t", "16", "-lm", "mmap",
      "--moe-cache-mib", "1500", "--moe-cache-cpu-share", "1.0"]),
    ("t16_c4096f16_t16_cache900_share90", ["LLAMA_MOE_CACHE_DIRECT_IO=0"],
     BASE + ["-cmoe", "-t", "16", "-lm", "mmap", "--moe-cache-mib", "900", "--moe-cache-cpu-share", "0.9"]),
]
only = sys.argv[1:]
for name, env, args in CONFIGS:
    if only and name not in only:
        continue
    cmd = [PY, "-u", os.path.join(HERE, "bench_llamacpp.py"), "--name", name, "--prompts", "0", "--n", "64", "--runs", "2"]
    for e in env:
        cmd += ["--env", e]
    cmd += ["--"] + args
    print(">>>", name, " ".join(args), env, flush=True)
    subprocess.run(cmd)
