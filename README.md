[English](README.md) | [한국어](README.ko.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-32654f)](LICENSE)
![Target: Solar-Open-100B Q4_K_M](https://img.shields.io/static/v1?label=Target&message=Solar-Open-100B%20Q4_K_M&color=315578)
![Platform: Windows 11 / CUDA](https://img.shields.io/static/v1?label=Platform&message=Windows%2011%20%2F%20CUDA&color=555e6a)

# Solar-Tiered-MoE

Solar-Tiered-MoE (`sx` in the code and reports) is an independent batch-1 inference engine for Upstage’s Solar-Open-100B. It is unaffiliated with Upstage. It runs the [62.3 GB GGUF](https://huggingface.co/mradermacher/Solar-Open-100B-i1-GGUF/tree/main) (`i1-Q4_K_M`, 62.26 GB in the reports) without requantizing the weights or skipping layers or selected experts. Every layer evaluates all top-8 routed experts and the shared expert for every token.

On an RTX 4060 Ti 8 GB, 32 GB DDR4-3200, NVMe and an i5-13400F, the final build (`sxf`) decoded at **11.55–13.51 tok/s** on T1–T3, T5 and T6. Alternating domains (T7) gave **9.01 tok/s** and an 8K context (T4) gave **9.49 tok/s**.

## Seven adversarial streams

Both engines replayed the same [token streams](results/stress/streams/) with teacher forcing on an otherwise quiet Windows 11 machine. Each stream started in a fresh process. The Python client timed `sxf`. The llama.cpp b13683 CUDA baseline used server-side `predicted` timings, excluding HTTP round trips.

Decode is in tok/s, with the slowest 64-token window in parentheses. Prefill is the total time per stream. For T4, paired values show llama.cpp with default `-ub 512` first and `-b 8192 -ub 8192` second.

| Stream | sxf decode | llama.cpp decode | Decode ratio | sxf prefill | llama.cpp prefill |
|---|---:|---:|---:|---:|---:|
| T1: Long Korean text, 2048 tokens | **12.39** (10.73) | 4.74 (3.26) | ×2.61 | 7.0 s | 41.1 s |
| T2: 9 turns, new domain each turn | **11.55** (7.86) | 3.79 (1.89) | ×3.05 | 42.5 s | 463.1 s |
| T3: 512 random tokens | **13.39** (9.45) | 5.26 (2.82) | ×2.55 | 6.5 s | 41.8 s |
| T4: 8092-token document + 256 output tokens | **9.49** (8.20) | 3.86 (3.00) / 3.24 (2.32) | ×2.46 / ×2.93 | **20.8 s** | 917.1 s / **95.5 s** |
| T5: Math with reasoning, 1536 tokens | **11.87** (9.72) | 4.45 (2.78) | ×2.67 | 7.3 s | 43.3 s |
| T6: C++ code, 1536 tokens | **13.51** (8.63) | 5.98 (2.22) | **×2.26** | 7.1 s | 44.8 s |
| T7: 6 domains, switching every 32 tokens | **9.01** (7.99) | 2.72 (2.08) | ×3.31 | 7.0 s | 45.5 s |

**8K prefill.** The default llama.cpp run took 917.1 s across three segments, excluding KV restore time. A single large microbatch reduced that to **95.5 s**. The same prompt took **20.8 s** on `sxf`. See [the stress report](REPORT_STRESS.md) §§0.1, 2.2 and 3.1 and the [measurement tables](results/stress/summary.md).

## How inference works

- **Three memory tiers.** The GPU computes experts in VRAM and the CPU computes those in RAM. A miss in both caches triggers an NVMe read from the GGUF.
- **Routing prefetch.** The current layer’s post-attention residual predicts the next layer’s expert requests. Early reads overlap with computation. The actual router still selects the experts.
- **Long prompts.** Layer-major prefill groups tokens by expert and uses Tensor Cores for attention. Split-K attention divides work across the cached context during 8K decode.
- **Memory pressure.** The engine locks RAM slots with `VirtualLock` and releases them with `MEM_DECOMMIT`. It shrinks and regrows the VRAM cache against the DXGI budget.

## Where throughput drops

- **14 GiB of competing RAM use.** The worst run (`sx3`, an intermediate build) reached **4.46 tok/s**, effectively tied with llama.cpp at **4.60 tok/s**. A repeat with `sxf` reached **8.54 tok/s**. Available cache space varied between runs. See [pressure results](results/stress/pressure/summary.md) and §4.4 of the stress report.
- **Domain changes.** T7 touched 4041 distinct experts in 128 tokens, exceeding 2752 combined cache slots. NVMe traffic rose to 0.357 GB/token and decode fell to 9.01 tok/s.
- **Long context.** In T4 the KV cache reduced VRAM expert slots from 284 to 190. Attention also cost an extra 7 ms/token.
- **Scope.** The implementation targets Windows/WDDM, CUDA and one user at batch 1. These measurements cover one machine and the tested quantization.

## Agreement with the float64 reference

[Six streams](results/stress/summary.json) covered **7,425 positions**. T2 rewinds chat history and had no float64 reference. Both engines matched the reference top-1 at **100% of non-tie positions** where both top-two margins exceeded 0.5 nat. The table includes ties. Mean `|Δlogp|` was lower for `sxf` on each stream.

| Stream | Positions | sxf top-1 | llama.cpp top-1 | sxf mean \|Δlogp\| | llama.cpp mean \|Δlogp\| |
|---|---:|---:|---:|---:|---:|
| T1 | 2048 | 99.22% | 98.83% | 0.0121 | 0.0181 |
| T3 | 512 | 96.09% | 90.04% | 0.0286† | 0.0641† |
| T4 | 256 | 99.22% | 98.83% / 97.66% (`-ub 8192`) | 0.0116 | 0.0223 / 0.0193 |
| T5 | 1536 | 99.61% | 99.61% | 0.0081 | 0.0122 |
| T6 | 1536 | 99.80% | 99.54% | 0.0046 | 0.0078 |
| T7 | 1537 | 98.50% | 96.94% | 0.0249 | 0.0325 |

† The comparison uses the forced token except on T3, where random tokens fell outside llama.cpp’s top-10. T3 uses the reference top-1 token. T4 follows the microbatch order above.

[Tokenizer checks](results/stress/tok_parity.json) matched on **87/87** cases with special-token parsing enabled. Round trips and streaming decode also passed 87/87. Plain text matched on 83/87 because `sx` treats control-token strings in user text literally. See [§6 of the stress report](REPORT_STRESS.md).

## Quickstart

Use PowerShell from the repository root on Windows 11 x64. The tested setup used Python 3.12, an AVX2 CPU, an NVIDIA driver supporting CUDA 13.5 and Visual Studio Build Tools with MSVC x64 and the Windows SDK. [build.ps1](engine/build.ps1) targets `sm_89` and expects CUDA under `.venv\Lib\site-packages\nvidia\cu13`.

[nvcc_env.bat](bench/src/nvcc_env.bat) uses an initialized x64 developer shell or finds MSVC with `vswhere.exe`. To override detection, set `$env:SX_VCVARS64` to the full path of `vcvars64.bat` before building.

### Build the DLL and CLI

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install numpy tokenizers huggingface_hub psutil
& $py -m pip install nvidia-cuda-nvcc==13.5.79.post1 nvidia-cuda-runtime==13.5.76 nvidia-cuda-cccl==13.3.5.0.6 nvidia-cuda-crt==13.5.79 nvidia-nvvm==13.5.79
.\engine\build.ps1
Get-Item .\engine\build\sx.dll, .\engine\build\sx_main.exe
```

### Download the model and start chat

[download_model.py](scripts/download_model.py) downloads the model card and GGUF to `models/`. The [Python binding](scripts/sx.py) also needs the official tokenizer. Keep the GGUF on NVMe. If the files are already present at the paths below, run only the last command.

```powershell
& $py .\scripts\download_model.py
& $py -c "from huggingface_hub import hf_hub_download as get; get('upstage/Solar-Open-100B', 'tokenizer.json', local_dir='models/tokenizer')"
.\chat.bat
```

- `models/Solar-Open-100B.i1-Q4_K_M.gguf`
- `models/tokenizer/tokenizer.json`

In [chat](chat.bat), use `/stats` for cache hits, `/reset` to clear history and `/exit` to quit.

For a native CLI check after exiting chat, pass [a prompt encoded as token IDs](results/ref/p0_prompt.txt) to [sx_main](engine/sx_main.cpp). It prints timings, generated token IDs and cache statistics.

```powershell
.\engine\build\sx_main.exe .\models\Solar-Open-100B.i1-Q4_K_M.gguf .\results\ref\p0_prompt.txt 128
```

### Runtime switches

Set these before starting the process, for example `$env:SX_ATILE = "2"`. Defaults come from [engine.cpp](engine/engine.cpp) and [gpu_ops.cu](engine/gpu_ops.cu).

| Variable | Default | Effect |
|---|---:|---|
| `SX_ATILE` | 2 | Prefill attention mode (0–3). Mode 2 uses Tensor Cores. |
| `SX_FXMM` | 2 | Prefill matrix kernel (0–2). Mode 2 uses 128×64 tiles. |
| `SX_BIGPF` | 128 | Token threshold for layer-major prefill. Set to 0 to disable. |
| `SX_VELASTIC` | 1 | Adjust VRAM slots to the DXGI budget. Set to 0 for a fixed cache. |
| `SX_VLO_MB` / `SX_VHI_MB` | 64 / 320 | VRAM headroom in MiB that triggers shrinking and the target after shrinking. |
| `SX_RAMLOW_MB` | 1536 | Release RAM slots below this much available RAM in MiB. Set to 0 to disable. |
| `SX_PFLIMIT` | 6 | Maximum concurrent NVMe prefetch reads during decode. |

### Replay a benchmark

With `nvidia-smi` on PATH, run the [T7 stream](results/stress/streams/T7_domain_interleave.json) using the same PowerShell session.

```powershell
& $py .\scripts\stress.py sx local_T7 T7_domain_interleave
```

[stress.py](scripts/stress.py) writes new runs under `results/stress/runs/`. The repository includes summaries and replay inputs. Raw traces, reference dumps, old DLLs and baseline binaries are excluded. For llama.cpp comparisons, install `httpx` and place the b13683 CUDA server and its DLLs under `tools/llama-b13683/`. Regenerating T4 with `stress.py make` also reads documentation from a b13683 checkout at `tools/llama.cpp-src/`.

The optional VRAM pressure test (`--vram`) requires CUDA-enabled PyTorch. By default, [pressure.py](scripts/pressure.py) runs `vram_hog.py` with the current Python interpreter (`sys.executable`). If PyTorch is in a separate environment, set `$env:SX_TORCH_PY` to the full path of its `python.exe`. This setting affects only the VRAM load process.

## References and license

- [Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B) (Upstage)
- [Solar Open Technical Report](https://arxiv.org/abs/2601.07022)
- [Solar-Open-100B-i1-GGUF](https://huggingface.co/mradermacher/Solar-Open-100B-i1-GGUF) (mradermacher)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) ([b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683))
- [Round 1](REPORT.md) covers the engine design and baseline search. [Round 2](REPORT_STRESS.md) covers adversarial stress and numerical parity. Both reports are in Korean.
- [FS-CIL](https://github.com/jaeseo-park/fs-cil): Training-time MoE cache locality.

The original engine and tools are released under the [MIT License](LICENSE). See [third-party notices](NOTICE.md) for the adapted Upstage chat format and the ggml material.

Model weights and tokenizer files are downloaded separately. The weights are subject to the [Upstage Solar License](https://huggingface.co/upstage/Solar-Open-100B/blob/main/LICENSE). [Upstage’s code and tokenizer JSON](https://huggingface.co/upstage/Solar-Open-100B#license) are licensed under [Apache 2.0](licenses/Apache-2.0.txt).
