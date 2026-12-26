"""Markdown tables for REPORT.md, generated from the result JSON files (no hand-copied numbers)."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
from prompts import PROMPTS


def load(p):
    return json.load(open(os.path.join(ROOT, p), encoding="utf-8"))


def runs(r):
    for P in r["prompts"]:
        for ru in P["runs"]:
            yield P["index"], ru


def main_table(base, sxr):
    print("| 프롬프트 | 엔진 | 실행 | TTFT (s) | decode tok/s | peak VRAM (MiB) | peak RAM used (GiB, 시스템) | 프로세스 WS (GiB) | NVMe read (GB/tok) |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    B = {(pi, ru["run"]): ru for pi, ru in runs(base)}
    S = {(pi, ru["run"]): ru for pi, ru in runs(sxr)}
    for pi in range(3):
        for run in ("cold", "warm1"):
            b, s = B[(pi, run)], S[(pi, run)]
            print(f"| p{pi} {PROMPTS[pi][0]} | llama.cpp | {run} | {b['ttft_s']:.2f} | {b['decode_tok_s_server']:.2f} | {b['gpu_mib_peak']} | "
                  f"{b['ram_used_gib_peak']:.2f} | {b.get('proc_ws_gib_peak', 0):.2f} | {b['nvme_gb_per_tok']:.3f} |")
            print(f"| | **sx** | {run} | **{s['ttft_s']:.2f}** | **{s['decode_tok_s_client']:.2f}** | {s['gpu_mib_peak']} | "
                  f"{s['ram_used_gib_peak']:.2f} | {s.get('proc_ws_gib_peak', 0):.2f} | {s['nvme_gb_per_tok']:.3f} |")
    print()
    import statistics as st
    for run in ("cold", "warm1"):
        bb = [B[(pi, run)]["decode_tok_s_server"] for pi in range(3)]
        ss = [S[(pi, run)]["decode_tok_s_client"] for pi in range(3)]
        bt = [B[(pi, run)]["ttft_s"] for pi in range(3)]
        stt = [S[(pi, run)]["ttft_s"] for pi in range(3)]
        print(f"- {run}: decode 평균 llama.cpp {st.mean(bb):.2f} → sx {st.mean(ss):.2f} tok/s (**×{st.mean(ss) / st.mean(bb):.2f}**), "
              f"TTFT 평균 {st.mean(bt):.1f} → {st.mean(stt):.1f} s (×{st.mean(bt) / st.mean(stt):.1f})")


def sweep_table():
    import glob
    print("| 설정 | llama-server 인자 (요지) | TTFT cold (s) | decode cold | decode warm | NVMe GB/tok |")
    print("|---|---|---:|---:|---:|---:|")
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "llamacpp", "t*", "results.json"))):
        r = json.load(open(d, encoding="utf-8"))
        rr = {ru["run"]: ru for pi, ru in runs(r) if pi == 0}
        args = " ".join(r["server_args"]).replace("-fa on ", "")
        env = " ".join(f"{k}={v}" for k, v in r.get("env", {}).items())
        print(f"| {r['name']} | `{args}`{(' ' + env) if env else ''} | {rr['cold']['ttft_s']:.1f} | {rr['cold']['decode_tok_s_server']:.2f} | "
              f"{rr['warm1']['decode_tok_s_server']:.2f} | {rr['cold']['nvme_gb_per_tok']:.3f} |")


def exact_table(v):
    print("| 구현 (teacher-forced, 3 프롬프트 x 128 위치 = 384) | top-1 = exact | \\|Δlogprob\\| 평균 | p95 | 최대 | KL(exact‖·) 평균 | KL 최대 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, c in v["candidates"].items():
        a = c["all"]
        kl = (f"{a['kl_mean']:.4f} | {a['kl_max']:.3f}") if "kl_mean" in a else "– | –"
        print(f"| {name} | {a['top1_agree'] * 100:.1f}% | {a['dlp_teacher_mean']:.4f} | {a['dlp_teacher_p95']:.3f} | {a['dlp_teacher_max']:.3f} | {kl} |")


if __name__ == "__main__":
    base = load("results/llamacpp/baseline_t14/results.json")
    sxr = load("results/sx/" + (sys.argv[1] if len(sys.argv) > 1 else "sx_v2") + "/results.json")
    print("## main\n")
    main_table(base, sxr)
    print("\n## sweep\n")
    sweep_table()
    for f in ("validation_exact_v2.json", "validation_exact_emu.json", "validation_exact_emu2.json"):
        p = os.path.join(ROOT, "results", f)
        if os.path.exists(p):
            print(f"\n## {f}\n")
            exact_table(load(os.path.join("results", f)))
