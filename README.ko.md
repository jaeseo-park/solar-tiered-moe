[English](README.md) | [한국어](README.ko.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-32654f)](LICENSE)
![Target: Solar-Open-100B Q4_K_M](https://img.shields.io/static/v1?label=Target&message=Solar-Open-100B%20Q4_K_M&color=315578)
![Platform: Windows 11 / CUDA](https://img.shields.io/static/v1?label=Platform&message=Windows%2011%20%2F%20CUDA&color=555e6a)

# Solar-Tiered-MoE

Solar-Tiered-MoE는 Upstage의 Solar-Open-100B를 배치 1로 실행하는 독립 추론 엔진입니다. Upstage의 공식 프로젝트가 아닙니다. 코드와 보고서에서는 `sx`로 표기합니다. [62.3 GB GGUF](https://huggingface.co/mradermacher/Solar-Open-100B-i1-GGUF/tree/main)(`i1-Q4_K_M`, 보고서 기준 62.26 GB)를 재양자화 없이 읽습니다. 레이어를 건너뛰지 않으며, 매 토큰의 모든 레이어에서 라우터가 선택한 top-8 익스퍼트와 공유 익스퍼트를 전부 계산합니다.

RTX 4060 Ti 8 GB, DDR4-3200 32 GB, NVMe, i5-13400F 환경에서 최종 빌드(`sxf`)의 디코드 속도는 T1–T3, T5, T6에서 **11.55–13.51 tok/s**였습니다. 도메인을 번갈아 바꾼 T7에서는 **9.01 tok/s**, 8K 문맥을 쓴 T4에서는 **9.49 tok/s**였습니다.

## 적대적 스트림 7종

다른 부하가 적은 Windows 11 환경에서 스트림마다 새 프로세스를 띄워 두 엔진에 [동일한 토큰열](results/stress/streams/)을 강제로 입력했습니다(teacher forcing). `sxf`는 Python 클라이언트에서 시간을 쟀습니다. 비교 대상인 llama.cpp b13683 CUDA는 HTTP 왕복 시간을 제외한 서버 내부 `predicted` 값을 썼습니다.

디코드 단위는 tok/s이며 괄호 안은 가장 느린 64토큰 구간입니다. 프리필은 스트림별 합계입니다. T4에서 값을 두 개 병기한 열은 llama.cpp 기본값 `-ub 512`, 조정값 `-b 8192 -ub 8192` 순서입니다.

| 스트림 | sxf 디코드 | llama.cpp 디코드 | 디코드 배율 | sxf 프리필 | llama.cpp 프리필 |
|---|---:|---:|---:|---:|---:|
| T1: 한국어 장문 2048토큰 | **12.39** (10.73) | 4.74 (3.26) | ×2.61 | 7.0 s | 41.1 s |
| T2: 9턴 대화, 매 턴 도메인 전환 | **11.55** (7.86) | 3.79 (1.89) | ×3.05 | 42.5 s | 463.1 s |
| T3: 무작위 토큰 512개 | **13.39** (9.45) | 5.26 (2.82) | ×2.55 | 6.5 s | 41.8 s |
| T4: 문서 8092토큰 + 출력 256토큰 | **9.49** (8.20) | 3.86 (3.00) / 3.24 (2.32) | ×2.46 / ×2.93 | **20.8 s** | 917.1 s / **95.5 s** |
| T5: 사고 모드 수학 1536토큰 | **11.87** (9.72) | 4.45 (2.78) | ×2.67 | 7.3 s | 43.3 s |
| T6: C++ 코드 1536토큰 | **13.51** (8.63) | 5.98 (2.22) | **×2.26** | 7.1 s | 44.8 s |
| T7: 6개 도메인을 32토큰씩 교대 | **9.01** (7.99) | 2.72 (2.08) | ×3.31 | 7.0 s | 45.5 s |

**8K 프리필.** llama.cpp 기본 설정에서는 세 구간의 합계가 917.1 s였습니다. KV 복원 시간은 제외했습니다. 하나의 큰 마이크로배치로 처리하면 **95.5 s**로 줄었습니다. 같은 프롬프트를 `sxf`는 **20.8 s**에 처리했습니다. [2차 보고서](REPORT_STRESS.md) §0.1, §2.2, §3.1과 [측정 결과표](results/stress/summary.md)에 세부 조건이 있습니다.

## 추론 구조

- **3계층 익스퍼트 캐시.** VRAM에 있는 익스퍼트는 GPU가, RAM에 있는 익스퍼트는 CPU가 계산합니다. 두 캐시에 모두 없으면 NVMe의 GGUF에서 읽습니다.
- **라우팅 프리페치.** 현재 레이어의 어텐션 직후 잔차로 다음 레이어의 라우팅을 예측해 계산 중에 읽기를 시작합니다. 실제로 계산할 익스퍼트는 해당 레이어의 라우터가 결정합니다.
- **긴 문맥 처리.** 레이어 우선 프리필은 토큰을 익스퍼트별로 묶고 어텐션에 텐서코어를 씁니다. 8K 디코드에서는 split-K로 KV 캐시 구간을 나눠 어텐션을 병렬 계산합니다.
- **탄력 RAM과 VRAM.** RAM 슬롯은 `VirtualLock`으로 고정하고 `MEM_DECOMMIT`으로 반환합니다. VRAM 슬롯은 DXGI 예산을 감시하며 줄이거나 다시 늘립니다.

## 성능이 떨어지는 조건과 한계

- **다른 프로그램이 RAM 14 GiB를 사용한 경우.** 중간 빌드 `sx3`의 최악 기록은 **4.46 tok/s**로 llama.cpp의 **4.60 tok/s**와 사실상 동률입니다. 최종 빌드 `sxf`로 재측정했을 때는 **8.54 tok/s**였습니다. 회차마다 캐시에 쓸 수 있는 공간이 달랐습니다. [압박 실험 결과](results/stress/pressure/summary.md)와 2차 보고서 §4.4에 각 회차의 조건이 있습니다.
- **도메인 교대.** T7에서는 128토큰 동안 서로 다른 익스퍼트 4041개가 필요했습니다. 두 캐시의 슬롯 합계인 2752개를 넘어 NVMe 읽기가 0.357 GB/토큰까지 늘고 디코드는 9.01 tok/s로 떨어졌습니다.
- **긴 문맥.** T4에서는 KV 캐시가 커져 VRAM 익스퍼트 슬롯이 284개에서 190개로 줄었습니다. 어텐션에도 토큰당 7 ms가 더 걸렸습니다.
- **적용 범위.** Windows/WDDM과 CUDA 전용 구현으로 단일 사용자, 배치 1에 초점을 맞췄습니다. 측정 결과는 위 PC와 해당 양자화 파일에 한정됩니다.

## float64 기준 구현과의 정합성

[6개 스트림](results/stress/summary.json)에서 **7,425개 위치**를 비교했습니다. 대화 기록을 되감는 T2는 float64 기준값이 없어 제외했습니다. 기준 구현과 비교 엔진 양쪽에서 1위와 2위 차가 모두 0.5 nat을 넘는 **non-tie 위치의 top-1 일치율은 두 엔진 모두 100%**였습니다. 아래 표의 전체 일치율에는 근소한 차이로 순위가 갈리는 위치도 포함됩니다. 평균 `|Δlogp|`는 모든 스트림에서 `sxf`가 더 작았습니다.

| 스트림 | 위치 수 | sxf top-1 | llama.cpp top-1 | sxf 평균 \|Δlogp\| | llama.cpp 평균 \|Δlogp\| |
|---|---:|---:|---:|---:|---:|
| T1 | 2048 | 99.22% | 98.83% | 0.0121 | 0.0181 |
| T3 | 512 | 96.09% | 90.04% | 0.0286† | 0.0641† |
| T4 | 256 | 99.22% | 98.83% / 97.66% (`-ub 8192`) | 0.0116 | 0.0223 / 0.0193 |
| T5 | 1536 | 99.61% | 99.61% | 0.0081 | 0.0122 |
| T6 | 1536 | 99.80% | 99.54% | 0.0046 | 0.0078 |
| T7 | 1537 | 98.50% | 96.94% | 0.0249 | 0.0325 |

† 기본 비교 대상은 강제로 입력한 토큰입니다. T3은 무작위 토큰이 llama.cpp의 top-10 밖에 있어 기준 구현의 top-1 토큰으로 비교했습니다. T4의 마이크로배치 순서는 위와 같습니다.

[토크나이저 검사](results/stress/tok_parity.json)에서 특수토큰 파싱을 켜면 **87/87**건이 일치했습니다. 왕복 변환과 스트리밍 디코드도 87/87건을 통과했습니다. 평문 모드에서는 `sx`가 사용자 입력의 제어 토큰 문자열을 일반 텍스트로 처리하므로 83/87건이 일치했습니다. 자세한 내용은 [2차 보고서](REPORT_STRESS.md) §6에 있습니다.

## 빠른 시작

Windows 11 x64에서 저장소 루트를 PowerShell로 엽니다. 측정 환경은 Python 3.12, AVX2 지원 CPU, CUDA 13.5를 지원하는 NVIDIA 드라이버, MSVC x64와 Windows SDK가 설치된 Visual Studio Build Tools를 사용했습니다. [build.ps1](engine/build.ps1)은 `sm_89`를 대상으로 빌드하며 `.venv\Lib\site-packages\nvidia\cu13`에서 CUDA를 찾습니다.

[nvcc_env.bat](bench/src/nvcc_env.bat)은 이미 초기화된 x64 개발자 셸을 사용하거나 `vswhere.exe`로 MSVC 설치 위치를 찾습니다. 직접 지정하려면 빌드 전에 `$env:SX_VCVARS64`에 `vcvars64.bat`의 전체 경로를 설정하세요. 이 설정이 자동 탐색보다 우선합니다.

### DLL과 CLI 빌드

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install numpy tokenizers huggingface_hub psutil
& $py -m pip install nvidia-cuda-nvcc==13.5.79.post1 nvidia-cuda-runtime==13.5.76 nvidia-cuda-cccl==13.3.5.0.6 nvidia-cuda-crt==13.5.79 nvidia-nvvm==13.5.79
.\engine\build.ps1
Get-Item .\engine\build\sx.dll, .\engine\build\sx_main.exe
```

### 모델 다운로드와 채팅 실행

[download_model.py](scripts/download_model.py)는 모델 카드와 GGUF를 `models/`에 저장합니다. [Python 바인딩](scripts/sx.py)은 공식 토크나이저도 따로 읽습니다. GGUF는 NVMe에 두세요. 두 파일이 이미 아래 경로에 있으면 마지막 명령만 실행하면 됩니다.

```powershell
& $py .\scripts\download_model.py
& $py -c "from huggingface_hub import hf_hub_download as get; get('upstage/Solar-Open-100B', 'tokenizer.json', local_dir='models/tokenizer')"
.\chat.bat
```

- `models/Solar-Open-100B.i1-Q4_K_M.gguf`
- `models/tokenizer/tokenizer.json`

[채팅](chat.bat)에서 `/stats`로 캐시 적중률을 확인하고 `/reset`으로 대화 기록을 지울 수 있습니다. 종료 명령은 `/exit`입니다.

채팅을 종료한 뒤 [토큰 ID로 저장한 프롬프트](results/ref/p0_prompt.txt)를 [sx_main](engine/sx_main.cpp)에 넘겨 네이티브 CLI도 확인할 수 있습니다. 처리 시간, 생성한 토큰 ID와 캐시 통계가 출력됩니다.

```powershell
.\engine\build\sx_main.exe .\models\Solar-Open-100B.i1-Q4_K_M.gguf .\results\ref\p0_prompt.txt 128
```

### 실행 환경변수

프로세스를 시작하기 전에 `$env:SX_ATILE = "2"`처럼 설정합니다. 기본값은 [engine.cpp](engine/engine.cpp)와 [gpu_ops.cu](engine/gpu_ops.cu)에서 확인할 수 있습니다.

| 변수 | 기본값 | 동작 |
|---|---:|---|
| `SX_ATILE` | 2 | 프리필 어텐션 모드(0–3). 2는 텐서코어를 사용합니다. |
| `SX_FXMM` | 2 | 프리필 행렬곱 커널(0–2). 2는 128×64 타일을 씁니다. |
| `SX_BIGPF` | 128 | 레이어 우선 프리필을 시작하는 토큰 수입니다. 0이면 끕니다. |
| `SX_VELASTIC` | 1 | DXGI 예산에 따라 VRAM 슬롯 수를 조절합니다. 0이면 고정합니다. |
| `SX_VLO_MB` / `SX_VHI_MB` | 64 / 320 | VRAM 캐시 축소를 시작하는 여유 공간과 축소 후 목표 여유 공간입니다(MiB). |
| `SX_RAMLOW_MB` | 1536 | 가용 RAM이 이 값(MiB)보다 작으면 슬롯을 반환합니다. 0이면 끕니다. |
| `SX_PFLIMIT` | 6 | 디코드 중 동시에 진행할 수 있는 NVMe 프리페치 읽기 수입니다. |

### 벤치마크 재생

`nvidia-smi`가 PATH에 있으면 같은 PowerShell 세션에서 [T7 스트림](results/stress/streams/T7_domain_interleave.json)을 재생할 수 있습니다.

```powershell
& $py .\scripts\stress.py sx local_T7 T7_domain_interleave
```

[stress.py](scripts/stress.py)는 새 결과를 `results/stress/runs/`에 저장합니다. 저장소에는 요약표와 재생 입력을 포함하고 원시 트레이스, 기준값 덤프, 과거 DLL과 비교 엔진 바이너리는 제외했습니다. llama.cpp와 비교하려면 `httpx`를 설치하고 b13683 CUDA 서버와 DLL을 `tools/llama-b13683/`에 둡니다. `stress.py make`로 T4를 다시 만들려면 `tools/llama.cpp-src/`에 b13683 소스의 문서도 필요합니다.

선택 사항인 VRAM 압박 실험(`--vram`)에는 CUDA를 지원하는 PyTorch가 필요합니다. [pressure.py](scripts/pressure.py)는 기본적으로 현재 Python 인터프리터(`sys.executable`)로 `vram_hog.py`를 실행합니다. 별도 환경에 PyTorch를 설치했다면 `$env:SX_TORCH_PY`에 해당 환경의 `python.exe` 전체 경로를 설정하세요. 이 변수는 VRAM 부하를 만드는 프로세스에만 적용됩니다.

## 참고 자료와 라이선스

- [Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B) (Upstage)
- [Solar Open Technical Report](https://arxiv.org/abs/2601.07022)
- [Solar-Open-100B-i1-GGUF](https://huggingface.co/mradermacher/Solar-Open-100B-i1-GGUF) (mradermacher)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) ([b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683))
- [1차 보고서](REPORT.md)는 엔진 설계와 비교 설정 탐색을, [2차 보고서](REPORT_STRESS.md)는 적대적 스트레스 실험과 수치 정합성을 다룹니다. 두 문서 모두 한국어입니다.
- [FS-CIL](https://github.com/jaeseo-park/fs-cil): 학습 시점의 MoE 캐시 지역성 연구.

자체 개발한 엔진과 도구에는 [MIT 라이선스](LICENSE)가 적용됩니다. Upstage 채팅 템플릿을 응용한 부분과 ggml 관련 자료의 출처 및 라이선스는 [제3자 고지](NOTICE.md)에 정리했습니다.

모델 가중치와 토크나이저는 저장소에 포함하지 않습니다. 별도로 받는 모델 가중치에는 [Upstage Solar License](https://huggingface.co/upstage/Solar-Open-100B/blob/main/LICENSE)가, [Upstage의 코드 및 토크나이저 JSON](https://huggingface.co/upstage/Solar-Open-100B#license)에는 [Apache 2.0](licenses/Apache-2.0.txt)이 적용됩니다.
