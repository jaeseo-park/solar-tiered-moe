# Solar-Open-100B 를 8 GB VRAM PC 에서 대화 가능한 속도로 — 자체 엔진 `sx` 최종 보고서

- 작성: 2026-12-24
- 대상 PC: i5-13400F, DDR4-3200 32 GB, RTX 4060 Ti 8 GB, NVMe, Windows 11
- 모델: `mradermacher/Solar-Open-100B-i1-GGUF` 의 `i1-Q4_K_M`
  - 단일 파일 62.26 GB 이고, 베이스라인과 sx 가 같은 파일을 읽는다.
  - 102.6B 파라미터에 토큰당 12B 가 활성이다.
- 비교 대상: llama.cpp b13683 CUDA 13 빌드의 최적 설정 (16개 설정 탐색 결과)
- **2차 적대적 스트레스 테스트·정합성 검증 (2026-12-25)은 `REPORT_STRESS.md`** 에 있다. 7개 적대 스트림, RAM·VRAM 압박, 6개 스트림 float64 기준 대조, 엔진 추가 개선을 다룬다.

## 요약

| | llama.cpp (최적 설정 t14) | **sx (자체 엔진)** | 배율 |
|---|---:|---:|---:|
| decode tok/s, cold, 3 프롬프트 평균 | 4.21 | **11.61** | **×2.76** |
| decode tok/s, warm, 3 프롬프트 평균 | 4.14 | **12.56** | **×3.03** |
| TTFT cold (프롬프트 92–100 토큰) | 41.7 s | **6.8 s** | ×6.1 |
| TTFT warm | 52.5 s | **5.3 s** | ×9.9 |
| peak VRAM (시스템 전체, 8188 MiB 중) | 7414–7519 MiB | 7483 MiB | |
| peak RAM 사용 (시스템 전체, 31.8 GiB 중) | 31.6 GiB (99%) | 26.9 GiB (85%) | |
| NVMe 읽기, decode 중 (GB/token) | 0.12–0.16 | 0.13–0.22 | |
| exact(float64) 와 top-1 일치, teacher-forced 384 위치 | 98.7% | **99.7%** | |
| exact 대비 teacher 토큰의 평균 \|Δlogprob\| | 0.0143 | **0.0087** | |

**속도.** 같은 GGUF 의 같은 Q4_K/Q6_K 가중치를 그대로 쓰고 decode 가 2.8–3.0배, TTFT 가 6–10배 빠르다.
- 재양자화, 레이어나 익스퍼트 스킵, 더미 가중치는 없다.
- 매 토큰, 매 레이어에서 128개 routed expert 중 라우터가 고른 top-8 을 전부 계산한다. shared expert 도 매번 계산한다.
- 속도 수치는 sx 쪽이 Python 클라이언트에서 잰 값(보수적), llama.cpp 쪽이 서버 내부 측정치(`predicted_per_second`)다.

**품질.**
- 기준은 float64 로 계산한 기준 구현(exact)이다. 별도로 만들었고 GGUF 역양자화가 비트 단위로 일치한다. 이 기준에 sx 가 llama.cpp 보다 가깝다.
- 같은 문맥에서 sx 와 llama.cpp 의 top-1 토큰 일치율은 98.96% (380/384) 다. 어긋난 4곳은 모두 sx 쪽이 exact 와 같다.
- 자유 생성 원문은 p1 에서 128 토큰이 전부 같다. p0 과 p2 는 exact 기준 0.25 nat 이하의 근소 차이 지점에서 갈린다. llama.cpp 도 자기 자신의 1·2회차 실행끼리 같은 종류의 지점에서 갈린다 (§7).

**안정성.** 측정 중 OOM 이나 페이지 파일 스래싱은 없었다.
- VRAM 은 0.45 GiB 를 남기고 자동으로 예산을 잡는다.
- RAM expert 캐시는 `VirtualLock` 으로 고정한다.
- 파일은 OS 캐시를 거치지 않고 읽는다 (`FILE_FLAG_NO_BUFFERING`).

**대화.** 한국어 대화 CLI 는 `chat.bat` 이다. 생성 중 창 제목에 tok/s 가 실시간으로 표시된다 (§9).

---

## 1. 하드웨어 프로파일링과 병목 지도

### 1.1 측정값

| 항목 | 측정값 | 측정 도구 / 원자료 |
|---|---|---|
| CPU | i5-13400F: 6 P-core + 4 E-core, 10코어 16스레드. SSE4.2, AVX2, FMA, F16C, BMI2, **AVX-VNNI** 지원, AVX-512 없음 | `bench/src/hwprobe.exe`, `results/hw_probe.txt` |
| RAM | 31.82 GiB DDR4-3200 2채널 | 〃 |
| RAM 읽기 대역폭 | 스레드 1개 29.9 GB/s, 4개 41.8 GB/s, 16개 42.2 GB/s (이론 51.2 GB/s 의 82%). NT 쓰기 40–45 GB/s | 〃 |
| GPU | RTX 4060 Ti 8188 MiB, sm_89, 34 SM, L2 32 MB. 이론 288 GB/s, 읽기 커널 233 GB/s, D2D 231 GB/s. CUDA 가 보는 여유는 6.91 GiB (화면 출력 등 다른 사용분이 0.8–1 GiB) | `bench/src/pciebench.exe`, `results/hw_pcie.txt`, `hw_gpu.txt` |
| PCIe | Gen4 **x8**. H2D pinned 13.1 GB/s, pageable 12 GB/s, D2H 13.2 GB/s | 〃 |
| 실행 지연 | 커널 런치 5.9 µs, 런치+동기화 8.1 µs, CUDA graph 안의 커널은 0.55 µs | 〃 |
| NVMe 순차 읽기 | 1–16 MB 블록, QD≥4 에서 **6.63–6.67 GB/s**. 4 KB QD1 은 224 MB/s (18 µs) | `bench/src/diskbench.exe`, `results/hw_diskbench.txt` |
| NVMe 랜덤 읽기 | 4 KB: QD1 66 MB/s, QD32 567 MB/s (138K IOPS). 1 MB QD8: 6.66 GB/s | 〃 |
| mmap page-fault 읽기 | 2.8 MiB 영역(= expert 행렬 1개) 랜덤 접근 기준. 스레드 1개 **1.0 GB/s**, 4개 2.2 GB/s, 8개 3.6 GB/s, 16개 5.7 GB/s | 〃 (llama.cpp 기본 mmap 경로와 같은 방식) |
| 디스크 | C: 953 GB, 모델을 받은 뒤 여유 344 GB | `df` |

### 1.2 토큰 하나가 요구하는 데이터

GGUF 메타데이터에서 읽은 모델 구조는 다음과 같다.
- `glm4moe` 구조이고 48 레이어가 전부 MoE 다.
- hidden 4096, Q 헤드 64개 × 128, KV 헤드 8개.
- 라우팅: routed expert 128개 + shared 1개, sigmoid top-8. expert FF 폭은 1280.
- vocab 196608.

| 묶음 | 크기 | 매 토큰 읽는 양 |
|---|---:|---:|
| routed expert 1개: gate·up 은 Q4_K 2.95 MB 씩, down 은 Q4_K 2.95 MB 또는 Q6_K 4.30 MB | 8.85 / 10.20 MB, 평균 9.52 MB | |
| routed expert 전체 6144개 (= 48 × 128) | 58.5 GB (54.5 GiB), 파일의 94% | 384개 × 9.52 MB = **3.66 GB** |
| dense: attention 2.06 GB, shared expert 0.46 GB, router 0.10 GB, 출력 head Q6_K 0.66 GB | 3.28 GB (3.06 GiB) | 3.28 GB (전부) |

routed expert 3.66 GB 를 어디서 읽느냐에 따라 토큰당 시간이 다음과 같이 정해진다.

| 3.66 GB 의 출처와 계산 위치 | 측정 대역폭 | 토큰당 시간 | 이것만으로 정해지는 상한 |
|---|---:|---:|---:|
| VRAM 에 두고 GPU 가 계산 | 233 GB/s | 15.7 ms | (expert 를 둘 VRAM 이 2.9 GiB 뿐이라 전체의 5.3% 만 가능) |
| RAM 에 두고 CPU 가 계산 (AVX2/VNNI) | 41.8 GB/s | 87.5 ms | 11.4 tok/s |
| RAM 에서 PCIe 로 GPU 에 보내 계산 | 13.1 GB/s | 279 ms | 3.6 tok/s |
| NVMe 직접 읽기 (1 MiB, QD16) | 6.65 GB/s | 550 ms | 1.8 tok/s |
| NVMe mmap page fault (스레드 16 / 1개) | 5.7 / 1.0 GB/s | 0.64 / 3.66 s | 1.6 / 0.27 tok/s |

### 1.3 병목 지도에서 나온 설계 원칙

1. **RAM 에 있는 expert 는 CPU 가 그 자리에서 계산한다.** PCIe Gen4 x8 의 13 GB/s 는 DRAM 42 GB/s 의 1/3 이다. 그래서 GPU 로 보내서 계산하면 오히려 느리다.
2. **NVMe 는 critical path 에서 빼야 한다.** 32 GB RAM 은 expert 54.5 GiB 의 36% 정도만 담는다. NVMe 는 가장 좋은 접근 방식(대형 비동기 직접 읽기)으로도 DRAM 의 1/6 이다. 4 KB page fault 는 DRAM 의 1/40 에 불과하다. 그러므로 NVMe 읽기는 미리 예측해서 계산과 겹쳐야 한다.
3. **VRAM 은 작지만 RAM 보다 5.6배 빠르다.** VRAM 에서 dense 3.06 GiB, KV, 화면 출력분을 빼면 expert 는 2.9 GiB(326개)밖에 못 담는다. 그래도 한 대화 안에서 자주 쓰이는 expert 를 여기 두면 CPU 가 읽을 양이 그만큼 준다.
4. **dense 부분에는 줄일 수 없는 하한이 있다.** 토큰당 3.28 GB 를 233 GB/s 로 읽으므로 14 ms 다. 레이어 사이의 데이터 의존성 때문에 CPU 단계와 겹칠 수도 없다.

---

## 2. 모델 확보

- `scripts/download_model.py` 로 `mradermacher/Solar-Open-100B-i1-GGUF` 의 `Solar-Open-100B.i1-Q4_K_M.gguf` 하나만 받았다 (62,256,615,840 B, `models/`).
  - Xet chunk 캐시를 끄고 받아서 디스크에 중복 사본이 생기지 않았다.
  - llama.cpp 와 sx 가 이 파일 하나를 함께 읽는다. 변환본이나 재양자화본은 없다.
- 토크나이저와 채팅 템플릿(17 MB)은 `upstage/Solar-Open-100B` 에서 받았다 (`models/tokenizer/`).
  - 두 엔진에 보낸 프롬프트 문자열은 `scripts/prompts.py` 가 만든다.
  - 이 문자열이 공식 jinja 템플릿 렌더링 결과와 4가지 reasoning effort 모두에서 일치함을 확인했다.
  - 벤치는 `reasoning_effort=low` 로 했다. 빈 think 블록 뒤에 바로 답이 나온다.

## 3. 베이스라인: llama.cpp b13683 (CUDA)

`scripts/sweep_llamacpp.py` 로 16개 설정을 실측했다 (p0, 64 토큰, 서버를 새로 띄운 1회차(cold) / 같은 요청 2회차(warm)).

| 설정 | llama-server 인자 (공통 `-fa on`) | TTFT cold (s) | decode cold | decode warm | NVMe GB/tok |
|---|---|---:|---:|---:|---:|
| t01 | `-c 4096 --moe-cache-fit` (VRAM 자동 적재) | 8.1 | 1.68 | 1.76 | 2.084 |
| t02 | t01 + `LLAMA_MOE_CACHE_DIRECT_IO=1` | 8.1 | 1.69 | 1.75 | 2.086 |
| t03 | t01 + `LLAMA_MOE_CACHE_DIRECT_IO=0` | 35.3 | 1.50 | 1.47 | 0.246 |
| t04 | `-c 2048 -ctk q8_0 -ctv q8_0 --moe-cache-fit` | 8.3 | 1.94 | 2.08 | 1.766 |
| t05 | t01 + `--moe-cache-cpu-share 0.3` | 8.3 | 1.77 | 2.07 | 1.723 |
| t06 | `-c 4096 -cmoe -t 10` (expert 를 전부 CPU, mmap) | 41.1 | 2.70 | 2.51 | 0.228 |
| t07 | `-cmoe -t 6` | 43.3 | 2.31 | 2.63 | 0.229 |
| t08 | `-cmoe -t 10 -lm mmap --moe-cache-mib 900 --moe-cache-cpu-share 0.9` | 46.3 | 2.66 | 2.66 | 0.232 |
| t09 | t08 에서 cpu-share 0.5 | 41.0 | 2.18 | 2.27 | 0.229 |
| t10 | `-cmoe -t 8` | 41.3 | 2.55 | 2.52 | 0.227 |
| t11 | `-cmoe -t 16` | 43.5 | 2.89 | 2.91 | 0.218 |
| t12 | `-c 2048 -ctk q8_0 -ctv q8_0 -cmoe -t 10 -lm mmap --moe-cache-mib 1500 --moe-cache-cpu-share 0.9` | 41.2 | 3.32 | 3.72 | 0.223 |
| t13 | t12 에서 `-t 16` | 42.3 | 3.55 | 3.41 | 0.240 |
| **t14** | **t13 에서 `--moe-cache-mib 2000`** | **39.6** | **3.49** | **3.83** | 0.225 |
| t15 | t13 에서 cpu-share 1.0 | 41.4 | 3.16 | 3.34 | 0.210 |
| t16 | `-c 4096 -cmoe -t 16 -lm mmap --moe-cache-mib 900 --moe-cache-cpu-share 0.9` | 41.5 | 3.23 | 3.71 | 0.220 |

- **최종 베이스라인은 t14 다.**
  - 인자: `-c 2048 -fa on -ctk q8_0 -ctv q8_0 -cmoe -t 16 -lm mmap --moe-cache-mib 2000 --moe-cache-cpu-share 0.9`, 환경 변수 `LLAMA_MOE_CACHE_DIRECT_IO=0`.
  - attention 과 KV 는 GPU 에, routed expert 는 CPU(mmap) 에 둔다. VRAM 2000 MiB 를 hot expert 캐시로 쓴다.
  - 3 프롬프트 × 128 토큰 결과는 §5.1 에 있다.
- 자동 적재(`--moe-cache-fit`)는 TTFT 가 짧다. 대신 decode 중 NVMe 를 토큰당 2 GB 읽어 1.7–2.1 tok/s 에 머문다.
- mmap 경로(`-cmoe`)는 decode 가 더 빠르다. 하지만 prefill 이 page fault 로 1 GB/s 안팎에 묶여 TTFT 가 40 s 대다.

## 4. 자체 엔진 `sx` 의 설계

C++/CUDA 로 처음부터 작성했다 (`engine/`, C++/CUDA 약 4,200 줄). 벤치·검증·채팅용 Python 도구는 `scripts/` 에 약 2,000 줄이다.
- GGUF 파서, CPU·GPU 커널, 캐시와 I/O 스케줄러를 직접 구현했고 DLL 로 빌드한다.
- Python 바인딩은 `scripts/sx.py` 다.

```
             ┌───────────────────────────── GPU: RTX 4060 Ti (VRAM 상주: dense 3.06 GiB, KV f16, expert 캐시 326개) ─┐
 토큰 ──▶    │ 레이어 l 의 CUDA graph 1개:                                                                      │
             │  combine(l-1) → RMSNorm → QKV (f32 활성) → RoPE + KV 저장 + attention → O (f32 활성)            │
             │  → RMSNorm → router(l) + 예측 router(l+1) → top-8 (+bias, sigmoid 정규화)                       │
             │  → [shared expert + VRAM 에 있는 routed expert] gate/up → SwiGLU → down                        │
             │  → 다음 레이어 attention 가중치를 L2 에 미리 올림                                                │
             └───────┬────────────────────────────────────────────────────────────────────▲────────────┘
     host-mapped 메모리 │ route: id 8개, 가중치, gpu_mask, l+1 예측 8개, q8_1 입력                │ CPU expert 출력합
     CPU 는 스핀 대기    ▼                                                                    │ (host-mapped)
             ┌──────────────────────────────────────────────────────────────────────────────┴────────────┐
             │ CPU 10 스레드 (P 6 + E 4), AVX2/AVX-VNNI: RAM 에 있는 routed expert 계산                       │
             │  64행(gate/up)·128행(down) 단위 work-stealing. 읽기가 끝난 expert 부터 계산                     │
             │ I/O 스레드 (IOCP): NVMe → RAM 슬롯. unbuffered 1 MiB 단위, 동시 16개                           │
             │  · 수요 읽기(miss) + l+1 예측 expert 프리페치                                                 │
             │ 승격 스레드: RAM → VRAM. 빈도 점수 상위 expert, 토큰당 최대 6개, 비동기 복사                     │
             └──────────────────────────────────────────────────────────────────────────────────────────────┘
   RAM expert 캐시 2200 슬롯 (19.5 GiB, VirtualLock)        NVMe: 나머지 expert, 원본 GGUF 를 그대로 읽음
```

### 4.1 expert 3계층 캐시

| 계층 | 용량 (ctx 2048) | 계산 위치 | 교체 정책 |
|---|---|---|---|
| VRAM | 326개 = 2.89 GiB (전체의 5.3%) | GPU, 레이어 안에서 바로 (호스트 왕복 없음) | 반감기 32 토큰의 사용 빈도 점수로 승격·강등. 토큰당 최대 6개 |
| RAM | 2200개 = 19.54 GiB (36%) | CPU, 제자리 계산 | 반감기 4 토큰의 CRF 점수 (LRU 에 가까움). 다음 레이어용 프리페치 슬롯은 보호 |
| NVMe | 나머지 | — | 수요 읽기와 예측 프리페치. GGUF 의 해당 바이트 범위를 그대로 읽는다 |

- 슬롯은 down 행렬의 형식(Q4_K / Q6_K)에 따라 두 클래스로 나눈다. 크기가 다르기 때문이다.
- RAM 캐시 크기는 시작할 때 "사용 가능한 물리 메모리 − 5 GiB" 로 자동으로 정한다.
- 정책은 실제 라우팅 trace 로 시뮬레이션해서 골랐다 (`scripts/cachesim.py`, 결과 `results/cachesim.txt`).

| RAM 클래스당 1100 슬롯일 때 토큰당 miss | LRU | CRF 반감기 8 | CRF 32 | CRF 128 | LFU (CRF ∞) | Belady (사후 최적) |
|---|---:|---:|---:|---:|---:|---:|
| p0 trace (219 토큰) | 16.0 | 16.5 | 23.0 | 34.4 | 39.7 | 7.5 |
| p2 trace (223 토큰) | 17.0 | 15.9 | 21.2 | 31.0 | 35.6 | 7.2 |
| p1 trace (v1 의 추론 분기 출력, 227 토큰) | 57.7 | 55.9 | 74.6 | 101.5 | 110.0 | 24.3 |

- RAM 계층은 최근성(LRU 에 가까운 짧은 반감기)이 가장 좋았다.
- VRAM 계층은 승격 비용이 있어서, 긴 반감기의 빈도 점수로 잘 안 바뀌는 hot expert 만 올리는 게 좋았다.
- 이 이중 키 정책으로 바꾸자 VRAM 계층까지 넣은 시뮬레이션에서 miss 가 21.5 → 12.1 개/토큰으로 줄었고, 실측은 8.5 → 11.4 tok/s 가 됐다.

### 4.2 다음 레이어 라우팅 예측과 NVMe 프리페치

- 레이어 l 의 attention 직후 잔차 h 에 레이어 l+1 의 post-attention norm 과 router 를 미리 적용한다. 이 값으로 l+1 의 top-8 을 예측한다. 이 계산은 GPU graph 안에서 router(l) 과 같은 커널로 처리된다.
- 예측된 expert 가 RAM 에도 VRAM 에도 없으면, CPU 가 레이어 l 을 계산하는 동안 NVMe 에서 미리 읽는다.
- p0 cold 에서 순위별 예측 적중률은 98.1 / 97.3 / 97.1 / 94.8 / 91.9 / 85.7 / 75.5 / 57.3% 다 (8개 평균 87.2%).
- NVMe 읽기는 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` 와 IOCP 로 1 MiB 요청 16개를 동시에 보낸다. 측정된 장치 한계에 근접한다.
- OS 파일 캐시를 쓰지 않으므로 58 GB 파일이 standby 메모리를 밀어내는 일이 없다.

### 4.3 GPU 쪽

- 레이어마다 CUDA graph 를 하나씩 만든다 (49개, head 포함). `pos`·`seq` 같은 상태는 device 메모리에 둔다.
- 레이어 결과는 CPU 가 host-mapped 메모리를 스핀 대기하며 받는다. 레이어마다 `cudaStreamSynchronize` 를 부르지 않는다.
- WDDM 에서는 GPU 가 짧은 일만 받으면 클럭을 내린다. 이를 막으려고 낮은 우선순위 스트림에서 keep-alive 커널을 돌린다. 이것만으로 6.1 → 8.1 tok/s 가 됐다.
- 커널:
  - Q4_K·Q6_K × q8_1 MMVQ. 행 하나를 warp 하나가 맡고 반복을 컴파일 시점에 펼쳤다.
  - attention 투영용 f32 활성 GEMV (§4.5).
  - RMSNorm 과 q8_1 양자화를 합친 커널, RoPE·KV 저장·attention 을 합친 커널.
  - router 2개를 한 번에 계산하는 GEMV, top-k 커널.
  - SwiGLU 와 q8_1 을 합친 커널, combine 커널.
  - 다음 레이어 가중치를 L2 에 미리 올리는 커널 (`prefetch.global.L2`).

### 4.4 CPU 쪽

- AVX2 와 AVX-VNNI(`vpdpbusd`) 로 Q4_K·Q6_K × q8_1 내적을 계산한다.
  - 활성은 GPU 가 만든 q8_1 블록을 그대로 받는다. 그래서 GPU 쪽과 같은 정수 내적을 한다.
  - 산술 규칙은 llama.cpp `ggml-cuda` 의 `vec_dot_q4_K_q8_1` / `vec_dot_q6_K_q8_1` 과 같다.
- 스레드는 P-core 6개와 E-core 4개다. I/O 완료는 P-core 0 의 HT 형제 스레드에서, keep-alive 와 승격 복사는 남는 HT 스레드에서 처리한다.
- expert 하나를 gate/up 64행, down 128행 조각으로 나눠 work-stealing 한다. NVMe 에서 읽기가 끝난 expert 부터 바로 계산을 시작한다.
- 측정된 실효 대역폭은 38.0 GB/s 로, DRAM 읽기 측정치 41.8 GB/s 의 91% 다 (§6).

### 4.5 정밀도 설계

- 가중치는 GGUF 의 Q4_K·Q6_K 를 그대로 쓴다. 활성 양자화는 llama.cpp CUDA 와 같은 q8_1 이고, KV 는 f16, 누산은 f32 다.
- 예외로 **attention 투영(QKV, O)의 입력만 f32 로 계산한다.** 가중치는 레지스터 안에서 정확히 역양자화한 뒤 f32 FMA 로 곱한다.
  - float64 기준과 비교해서 찾은 가장 큰 오차원이 이 지점이었다 (§7.5).
  - 비용은 decode 속도 약 1.5% 다.

### 4.6 prefill

- 레이어마다 다음 순서로 처리한다.
  1. 전체 토큰의 attention 을 GPU 에서 한 번에 계산한다.
  2. (토큰, expert) 배정을 expert 별로 묶는다.
  3. RAM 에 있거나 NVMe 에서 스트리밍하는 expert 는 CPU 가, VRAM 에 있는 expert 는 GPU 가 토큰 묶음으로 계산한다.
- 다음 레이어에 쓰일 expert 는 예측해서 미리 읽는다.
- p0 cold 에서 prefill 은 NVMe 를 6.46 GB/s 로 읽었다 (장치 한계의 97%).

---

## 5. 결과

### 5.1 최종 비교표: 3 프롬프트 × 128 토큰, greedy (temp 0), cold / warm

결과 JSON 에서 `scripts/report_tables.py` 로 생성한 표다.
- cold 는 프로세스를 새로 띄운 1회차, warm 은 같은 프로세스의 2회차다.
- VRAM 과 RAM used 는 시스템 전체 값이다. 측정 전 idle 상태에서 VRAM 976 MiB, RAM 5.3 GiB 가 이미 쓰이고 있었다.
- NVMe 는 decode 구간의 디스크 읽기 바이트 ÷ 생성 토큰 수다.

| 프롬프트 | 엔진 | 실행 | TTFT (s) | decode tok/s | peak VRAM (MiB) | peak RAM used (GiB) | 프로세스 WS (GiB) | NVMe (GB/tok) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| p0 ko_logic | llama.cpp | cold | 40.67 | 3.81 | 7453 | 31.57 | 26.14 | 0.143 |
| | **sx** | cold | **6.85** | **11.72** | 7483 | 26.92 | 20.27 | 0.215 |
| p0 ko_logic | llama.cpp | warm | 51.21 | 3.96 | 7437 | 31.57 | 26.07 | 0.146 |
| | **sx** | warm | **5.28** | **13.11** | 7483 | 26.87 | 20.27 | 0.167 |
| p1 ko_story | llama.cpp | cold | 43.79 | 4.86 | 7519 | 31.58 | 25.38 | 0.118 |
| | **sx** | cold | **6.91** | **12.61** | 7483 | 26.89 | 20.30 | 0.143 |
| p1 ko_story | llama.cpp | warm | 56.87 | 4.92 | 7515 | 31.57 | 25.40 | 0.117 |
| | **sx** | warm | **5.39** | **13.35** | 7483 | 26.85 | 20.30 | 0.132 |
| p2 code_lru | llama.cpp | cold | 40.50 | 3.97 | 7414 | 31.58 | 25.73 | 0.148 |
| | **sx** | cold | **6.72** | **10.51** | 7483 | 26.91 | 20.32 | 0.196 |
| p2 code_lru | llama.cpp | warm | 49.51 | 3.54 | 7483 | 31.58 | 25.69 | 0.157 |
| | **sx** | warm | **5.18** | **11.21** | 7483 | 26.91 | 20.32 | 0.189 |

- cold decode 평균은 4.21 → 11.61 tok/s (**×2.76**), TTFT 평균은 41.7 → 6.8 s (×6.1) 다.
- warm decode 평균은 4.14 → 12.56 tok/s (**×3.03**), TTFT 평균은 52.5 → 5.3 s (×9.9) 다.
- 엔진 내부 측정치는 클라이언트 값보다 4% 높다. p0 cold 기준 12.21 tok/s 이고, 차이는 Python 루프와 logits 복사 시간이다.
- sx 는 토큰당 NVMe 를 llama.cpp 보다 더 많이 읽는다. 예측 프리페치의 일부(약 40%)가 빗나가기 때문이다. 하지만 이 읽기는 계산과 겹치고 장치 최고 속도로 돌기 때문에 시간 비용이 훨씬 작다 (§6).

decode 중 expert 가 어디서 나왔는지는 다음과 같다. 엔진 카운터 기준이고, 토큰당 384개 선택을 나눈 비율이다.

| | VRAM | RAM | 읽는 중 (프리페치 도착 전) | miss (수요 읽기) | 토큰당 NVMe 읽기 |
|---|---:|---:|---:|---:|---:|
| p0 cold / warm | 52.6 / 57.7% | 43.9 / 39.8% | 2.4 / 1.7% | 1.1 / 0.8% | 22.6 / 17.5개 |
| p1 cold / warm | 52.4 / 55.5% | 45.9 / 42.9% | 1.0 / 1.0% | 0.7 / 0.7% | 15.0 / 13.9개 |
| p2 cold / warm | 40.2 / 44.7% | 56.9 / 52.5% | 1.8 / 1.8% | 1.1 / 1.0% | 20.5 / 19.7개 |

토큰당 NVMe 읽기 = 수요 읽기 + 프리페치 개수다. 엔진의 바이트 카운터(p0 cold 0.215 GB/tok)는 OS 디스크 카운터로 잰 값과 6개 실행 모두 소수 셋째 자리까지 같다.

### 5.2 개발 중 시도와 그 효과

개발 중 측정은 sx_main 으로 p0 1회 실행, 63–127 토큰이다. 조건이 조금씩 달라 정식 비교는 §5.1 이다.

| 단계 | decode tok/s | 무엇이 바뀌었나 |
|---|---:|---|
| 베이스라인 llama.cpp t14 | 3.81 / 3.96 | §3 |
| sx 첫 동작판 | 6.08 | 3계층 캐시, CPU/GPU 분할, l+1 예측 프리페치 |
| + GPU keep-alive | 8.08 | WDDM 저클럭 방지. GPU 앞단 시간이 크게 줄었다. 이 시점에 p0 첫 64 토큰이 llama.cpp 와 동일 |
| + 비동기 VRAM 승격 | 8.16 | 승격 복사를 별도 스레드로 옮겼다 |
| (측정 길이를 127 토큰으로) | 8.55 | 같은 코드 |
| + 이중 키 캐시 정책 | 11.39 / 12.07 (cold / warm) | RAM 은 CRF 반감기 4, VRAM 은 빈도 반감기 32. miss 21.5 → 12.1 개/토큰 (시뮬레이션) |
| + 레이어별 CUDA graph, warp-per-row MMVQ, 합친 커널 | 10.4–11.8 (편차 큼) | GPU 앞단은 줄었지만 레이어당 CPU 시간이 늘었다. 원인은 폴링하던 keep-alive 스레드가 CPU 워커 코어를 점유한 것 |
| + keep-alive 수정, ctx 2048, VRAM 여유 0.45 GiB | 12.2–12.9 | keep-alive 가 폴링 대신 드라이버 안에서 잠들고 남는 HT 스레드에 고정됨. VRAM expert 캐시 2.5 → 2.9 GiB. 편차 해소 |
| + 다음 레이어 attention 가중치 L2 프리페치 | ±잡음 범위, 유지 | 작은 이득 |
| **sx_v1 정식 벤치** (q8_1 attention) | p0 10.88 / 12.53, p1 7.70 / 7.77, p2 11.33 / 11.83 | p1 첫 토큰이 `<\|think\|>` 로 뒤집혀 추론 분기로 감. NVMe 0.6 GB/tok |
| **sx_v2 최종** (attention 투영 f32 활성) | p0 11.72 / 13.11, p1 12.61 / 13.35, p2 10.51 / 11.21 | 정밀도 수정 (§7.5). 속도 비용 약 1.5% |

같은 빌드에서 바로 이어 A/B 로 재 보고 버린 시도:
- **2레이어 앞 프리페치** (`prefetch=2`): l+2 예측은 정확도가 낮다. 빗나간 읽기가 대역폭을 잡아먹어 효과가 없었다.
- **l+2 에서 상위 2개 / 4개만 프리페치** (오늘 추가한 `SX_PF2N`): p0 기준 12.27 / 11.94 (기본) 대비 12.29 / 11.99 (상위 2개), 12.04 / 11.90 (상위 4개) 로 모두 잡음 범위였다.
- **프리페치 동시 요청 한도 조정**: 효과 없음.
- **f32 GEMV 를 warp 당 2행 / 4행으로**: microbench 에서 54 → 52 µs (4%) 로 차이가 작아 기본값(warp 당 1행)을 유지했다.

### 5.3 커널 microbenchmark (`SX_KBENCH=1`, 레이어 0 가중치가 L2 에 있는 상태)

| 커널 | 시간 |
|---|---:|
| QKV MMVQ: 초기판 → warp-per-row → 반복을 펼친 판 | 47–205 → 31–34 → 30.5–35 µs |
| O MMVQ: 초기판 → warp-per-row | 29.6 → 23.5–25 µs |
| QKV / O f32 활성 GEMV (최종 채택) | 54 / 42.5 µs |
| attention (pos 200, 64 헤드) | 26 µs |
| router ×2 / RMSNorm+q8 | 14.5 / 14 µs |
| 출력 head (Q6_K 660 MB) | 2.46 ms (267 GB/s) |
| 레이어 graph 1개, expert 제외 (q8 → f32 attention) | 271 → 316 µs |

f32 GEMV 를 CPU float64 역양자화 결과와 대조한 자가 검사는 최대 상대오차 9.7e-9 로 통과했다.

---

## 6. 병목이 깨진 이유: 제1원리 수식과 측정치

### 6.1 decode 시간 모델

레이어 l 의 작업은 다음 순서를 따른다.
1. GPU 가 attention 과 router 를 계산한다.
2. CPU 가 RAM 에 있는 expert 를 계산한다. 그동안 GPU 는 VRAM 에 있는 expert 와 shared expert 를 계산한다.
3. 결과를 합쳐 다음 레이어로 넘긴다.

레이어 사이에는 데이터 의존성이 있다. 그래서 토큰 하나의 시간은 다음과 같다.

```
T_token = Σ_l [ t_front + max( t_gpu_exp , t_cpu_exp + t_stall ) ] + t_head

t_front   ≈ (attention + router 가중치) / B_VRAM + 동기화       = 2.16 GB/48 / 233 GB/s + α
t_cpu_exp = 8 (1 − h_V) · S_e / B_DRAM                         (h_V: VRAM 적중률, S_e = 9.52 MB)
t_gpu_exp = (8 h_V + 1) · S_e / B_VRAM ≈ 0.2 ms                 → CPU 단계 안에 숨는다
t_stall   = 레이어 l 에 필요한데 아직 도착하지 않은 expert 의 남은 읽기 시간
t_head    = 0.66 GB / B_VRAM
```

### 6.2 측정으로 분해 (p0 cold, 127 토큰, 엔진 카운터)

| 구성 요소 | 측정 ms/token | 비중 | 제1원리 예측 |
|---|---:|---:|---|
| GPU 앞단 (combine, norm, QKV, attention, O, router) × 48 | 14.6 | 18% | 2.16 GB / 233 GB/s = 9.3 ms + 48 × 약 0.1 ms 넘김 비용 |
| CPU expert 계산 (레이어당 3.79개, 토큰당 1.73 GB) | 45.6 | 56% | 1.73 GB / 41.8 GB/s = 41.5 ms. **실효 38.0 GB/s, DRAM 측정치의 91%** |
| NVMe 대기 (6096 레이어 중 1337 에서 발생) | 17.2 | 21% | §6.5 |
| 출력 head | 2.87 | 4% | 0.66 GB / 233 GB/s = 2.83 ms |
| 기타 (작업 준비) | 0.48 | 1% | |
| **합계** | **80.8** | | 12.4 tok/s (엔진 측정 12.2) |

sx 가 깬 병목은 다음 다섯 가지다.

1. **CPU 가 읽을 바이트를 절반으로 줄였다.**
   - expert 의 5.3% 만 담는 VRAM 계층이 선택의 52.6% 를 처리한다. 한 대화 안의 라우팅은 소수의 hot expert 에 강하게 몰리기 때문이다.
   - CPU 가 토큰마다 DRAM 에서 읽는 양은 3.66 GB → 1.73 GB 로 줄었다.
   - 수식으로는 `t_cpu ∝ (1 − h_V)` 다. VRAM 적중률이 10%p 오를 때마다 48 × 0.8 × 9.52 MB / 41.8 GB/s = 8.7 ms/token 이 줄어든다.
2. **CPU 계산이 DRAM 대역폭의 91% 로 돈다.** q8_1 × Q4_K/Q6_K 를 VNNI 로 정수 내적하고, 10 스레드가 work-stealing 한다. 그래서 계산 시간이 데이터 이동량으로 정해진다.
3. **NVMe 를 critical path 에서 빼냈다.**
   - 87% 정확도의 l+1 예측으로 읽기를 한 레이어 일찍 시작한다.
   - 1 MiB × QD16 비동기 직접 읽기로 장치를 최고 속도로 쓴다.
   - decode 중 NVMe 사용률은 2.6 GB/s (장치의 39%) 에 그친다. 그 대가로 critical path 에 남은 시간은 17 ms/token 이다.
4. **RAM 을 OS 가 아니라 엔진이 관리한다.**
   - 19.5 GiB 를 잠근 슬롯 캐시로 쓰고, OS 파일 캐시를 우회한다.
   - 시스템 RAM 은 85% 에서 멈춘다. standby 페이지를 두고 벌어지는 경합이나 working-set trim 이 없다.
5. **GPU 앞단을 대역폭 하한 근처로 줄였다.**
   - 레이어별 CUDA graph, host-mapped 스핀 넘김, keep-alive 를 썼다.
   - 앞단은 14.6 ms 로, 하한 9.3 ms 에 넘김 비용이 더해진 수준이다.

### 6.3 llama.cpp 가 토큰당 263 ms 인 이유 (측정치와 추정)

llama.cpp 내부를 프로파일링하지는 않았다. 아래는 측정치에서 끌어낸 추정이다.

- `-cmoe` 는 routed expert 를 전부 mmap 한 파일에서 CPU 가 계산하게 한다.
  - 시스템 RAM 이 99% (31.6 GiB) 까지 차서, 새 페이지를 들일 때마다 OS 가 다른 페이지를 내보내야 한다.
  - decode 중 page fault 로 들어오는 양은 0.143 GB/token 이다.
- llama.cpp 의 page-in 속도는 prefill 에서 직접 드러난다.
  - p0 cold prefill 동안 NVMe 를 36.9 GB 읽는 데 40.7 s 가 걸렸다. **0.91 GB/s** 로, 스레드 1개의 mmap page-fault 측정치 1.02 GB/s 와 같은 수준이다.
  - decode 에서도 이 속도라면 0.143 GB 에 약 150 ms 가 걸린다. 계산 스레드가 이 시간 동안 멈춘다.
- 여기에 CPU expert 계산 (VRAM 캐시가 처리하지 못한 몫, 최대 3.66 GB / 41.8 GB/s = 88 ms) 과 GPU attention, head, 레이어마다의 CPU↔GPU 넘김이 더해진다. 합은 측정된 263 ms 와 맞는다.
- 핵심 차이는 읽는 양이 아니라 **읽는 방식**이다.
  - llama.cpp 는 토큰당 NVMe 를 sx 보다 덜 읽는다 (0.143 vs 0.215 GB).
  - 하지만 계산 스레드 안의 동기식 4 KB page fault (≈1 GB/s) 로 읽는다.
  - sx 는 미리 예측해서 1 MiB 비동기 직접 읽기 (≈6.6 GB/s) 로 계산과 겹친다.

### 6.4 TTFT

| | prefill 중 NVMe 읽기 | 시간 | 실효 속도 | 해석 |
|---|---:|---:|---:|---|
| llama.cpp p0 cold | 36.9 GB | 40.7 s | 0.91 GB/s | mmap page fault 속도 (스레드 1개 측정치 1.02 GB/s) |
| sx p0 cold | 44.2 GB | 6.85 s | **6.46 GB/s** | NVMe 장치 한계 6.65 GB/s 의 97% |
| sx p0 warm | 34.6 GB | 5.28 s | 6.56 GB/s | RAM 캐시에 남은 expert 만큼 덜 읽음 |

- 프롬프트 92 토큰 × top-8 이면 레이어마다 128개 expert 중 대부분이 한 번은 쓰인다.
- 그래서 prefill 은 원리적으로 "모델 대부분을 한 번 훑는" 작업이다. 시간은 `T_prefill ≈ V_read / B_NVMe` 로 정해진다.
- sx 는 이 식을 장치 한계 그대로 달성한다. 92 토큰의 계산은 스트리밍 뒤에 숨는다.

### 6.5 남은 한계와 다음 단계

- **NVMe 대기 17 ms/token (21%).**
  - 프리페치는 한 레이어(약 1.6 ms) 앞에서 시작한다. 그 사이 NVMe 가 줄 수 있는 양은 6.65 GB/s × 1.6 ms ≈ 10.6 MB, expert 1.1개 분량이다.
  - 그래서 한 레이어에 미보유 expert 가 2개 이상 몰리면 대기가 생긴다. 평균 필요량은 레이어당 0.47개다.
  - 해결하려면 더 멀리 보는 예측기가 필요하다. 지금의 l+2 예측은 정확도가 낮아 실패했다.
- **이 하드웨어의 물리 하한.**
  - 현재 VRAM 적중률(약 53%)에서 하한은 attention 9.3 ms + CPU DRAM 41.5 ms + head 2.8 ms = 53.6 ms (18.7 tok/s) 다.
  - sx 는 80.8 ms 로 이 하한의 66% 에 도달했다. NVMe 대기만 없애도 약 15.7 tok/s 가 된다.
- **VRAM 적중률은 40–58% 에 머문다.** VRAM 8 GB 에서 dense 3.06 GiB, KV, Windows 화면분을 빼면 expert 에 남는 자리가 2.9 GiB 뿐이다.
- **실행마다 결과가 약간 다를 수 있다.**
  - 어떤 expert 가 GPU 에서, 어떤 expert 가 CPU 에서 계산되는지는 캐시 상태에 따라 달라진다.
  - 두 경로는 같은 정수 내적을 하지만 float 합산 순서가 다르다. 그래서 exact 기준 0.2 nat 이하의 근소 차이는 실행마다 뒤집힐 수 있다.
  - llama.cpp 도 같은 성질을 보였다 (§7.4).
  - 이 흔들림의 증폭원은 expert 입력의 q8_1 양자화(llama.cpp 와 같은 산술)다. CPU 쪽을 AVX-VNNI 의 int16 내적(`vpdpwssd`)으로, GPU 쪽을 f32 활성으로 바꾸면 줄일 수 있다. 다만 CPU 커널 처리량이 DRAM 대역폭 아래로 떨어지지 않는지 검증이 필요해 이번 범위에서는 하지 않았다.

---

## 7. 품질 동등성 증명

### 7.1 방법

1. **exact 기준 구현** (`scripts/ref_exact.py`): glm4moe 를 PyTorch 로 따로 구현해 GPU 에서 float64 로 계산한다.
   - 같은 GGUF 의 Q4_K/Q6_K 를 역양자화해 쓴다. 이 역양자화는 gguf-py 의 기준 구현과 비트 단위로 같다 (텐서 4개에서 최대 차이 0.0).
   - 활성과 KV 도 float64 다. 즉 "`i1-Q4_K_M` 가중치를 활성 양자화 없이 계산한 이상적 결과" 를 나타낸다.
2. **teacher forcing**: llama.cpp cold 출력(3 프롬프트 × 128 토큰)을 공통 문맥으로 쓴다. exact, llama.cpp, sx 가 같은 384개 위치에서 다음 토큰 분포를 낸다.
   - llama.cpp 는 자기 출력이 곧 문맥이므로 그 실행의 top-10 logprob 을 그대로 쓴다.
   - sx 는 같은 토큰열을 prefill 과 decode 로 넣는다.
3. **자유 생성 원문 대조**: 각 엔진의 greedy 출력을 그대로 비교한다. 갈린 지점에서는 exact 가 어느 쪽을 더 높게 보는지 확인한다.

### 7.2 exact 대비 오차 (teacher-forced, 384 위치)

| 구현 | top-1 = exact | \|Δlogprob\| 평균 | p95 | 최대 | KL(exact‖·) 평균 | KL 최대 |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp 베이스라인 (t14) | 98.7% (379/384) | 0.0143 | 0.064 | 0.448 | – ¹ | – ¹ |
| sx v1 (q8_1 attention 입력) | 99.0% | 0.0148 | 0.059 | 0.869 | 0.0037 | 0.835 |
| **sx v2 (최종)** | **99.7% (383/384)** | **0.0087** | **0.041** | **0.169** | **0.0006** | **0.037** |

¹ llama-server 는 top-10 만 돌려주므로 전체 분포의 KL 은 계산할 수 없다.

### 7.3 sx 와 llama.cpp 직접 비교 (같은 문맥 384 위치, `scripts/tf_pairwise.py`)

- **top-1 토큰 일치율 98.96% (380/384).** teacher 토큰 logprob 차이는 평균 0.0147 이다.
- 세 구현 중 하나라도 top-1 이 다른 곳은 5곳뿐이다. 모두 exact 기준 0.26 nat 이하의 근소 차이 지점이다.

| 위치 | 문맥 (끝부분) | 후보 | exact | llama.cpp | sx |
|---|---|---|---:|---:|---:|
| p0 #16 | "…3가지 핵심 원인으로 악순환을" | **' 형성하고'** / ' 형성' | **−0.741** / −0.983 | −0.871 / **−0.831** | **−0.798** / −0.940 |
| p0 #19 | "…원인으로 악순환을 형성합니다." | **' 첫째'** / '␠␠\n\n' | **−0.895** / −1.154 | −1.553 / **−0.706** | **−0.934** / −1.023 |
| p0 #88 | "…수도권 과밀화로 지방 경제가" | **' 침체'** / ' 위축' | **−1.022** / −1.030 | −1.048 / **−0.995** | −1.099 / **−0.962** |
| p0 #95 | "…일자리·교육·의료 인프라가" | **' 수도권에'** / ' 집중' | **−1.381** / −1.384 | −1.436 / **−1.362** | **−1.322** / −1.407 |
| p2 #106 | "…capacity\n        self.cache =" | **' {}\n'** / ' {}' | **−0.670** / −0.753 | −0.726 / **−0.700** | **−0.655** / −0.769 |

굵은 글씨가 각 구현이 고른 토큰이다.
- sx 와 llama.cpp 가 갈린 4곳에서는 모두 sx 가 exact 와 같다.
- 나머지 1곳(p0 #88, exact 차이 0.008 nat)에서는 두 엔진 모두 exact 와 다르다.
- 오차가 가장 큰 지점 상위 3곳은 다음과 같다.
  - llama.cpp: p0 #19 의 0.448, p1 #0 의 0.207, p2 #1 의 0.178.
  - sx: p2 #0 의 0.169, p0 #19 의 0.130, p1 #49 의 0.097.

### 7.4 자유 생성 원문 대조

출력 원문 전체(cold·warm 모두)는 `results/outputs_compare.md` 와 부록 A 에 있다.

| 프롬프트 | llama.cpp cold vs sx cold | llama.cpp cold vs sx warm | llama.cpp cold vs llama.cpp warm (자기 자신) | 갈린 지점에서 exact 가 높게 본 쪽 |
|---|---|---|---|---|
| p0 ko_logic | 16번째 토큰에서 갈림 | 16 | **16** | ' 형성하고' (−0.741 vs −0.983): sx 와 llama.cpp warm 쪽 |
| p1 ko_story | **128 토큰 전부 동일** | 동일 | 동일 | — |
| p2 code_lru | 1 | **106** | 28 | #1: '#' (−1.242 vs −1.430) 으로 llama.cpp 쪽. #106: ' {}\n' 으로 sx 쪽. #28: ' 이중' 으로 llama.cpp cold 쪽 |

- **p1 은 두 엔진이 128 토큰 전부 같다.** greedy 에서 이 프롬프트는 프롬프트 문장을 되풀이하는데, 이는 모델 자체의 성질이다.
  - p1 의 128개 위치 모두에서 exact 의 top-1 도 같은 토큰이다. 엔진의 결함이 아니다.
  - 샘플링(채팅 CLI 기본값 temp 0.8) 에서는 정상적인 소설을 쓴다 (§9).
- **p0 은 16번째 토큰에서 갈린다.**
  - exact 기준 ' 형성하고' 와 ' 형성' 의 차이가 0.24 nat 인 근소 차이 지점이다.
  - llama.cpp 의 1회차와 2회차도 바로 이 지점에서 서로 갈렸다. 2회차는 sx 와 같은 ' 형성하고' 를 골랐다.
  - 갈리기 전 16개 토큰은 세 실행 모두 같다. 갈린 뒤에도 두 엔진 모두 '수도권 주거비 → 결혼·출산 지연', '지역 불균형 → 청년의 수도권 이주 → 지방 소멸' 을 원인으로 들며 같은 논리로 전개한다. 형식만 목록형(llama.cpp)과 서술형(sx)으로 다르다.
- **p2 는 sx cold 가 첫 단어에서 갈린다.**
  - '#' 과 '다음은' 은 exact 확률 28.9% 대 23.9% 의 근소 차이다. sx cold 는 '다음은' 을 골랐다.
  - 이후 LRU 를 리스트로 구현하는 다른 분기로 갔다. 128 토큰 안에 나온 부분(`get` 앞부분까지)은 문법과 LRU 동작이 맞다. 다만 `list.remove` 때문에 연산당 O(n) 인 단순한 구현이다. 이 분기는 exact 모델도 23.9% 로 보는, 모델 자신의 다른 선택지다.
  - sx warm 은 '#' 을 골라 llama.cpp cold 와 **106 토큰까지 같은 코드**를 냈다 (`Node` 클래스와 이중 연결 리스트). 106번째에서 exact 가 더 높게 보는 ' {}\n' 을 골랐다.
  - llama.cpp 자신의 2회차는 그보다 이른 28번째 토큰에서 1회차와 갈렸다.
  - 같은 문맥에서 측정하면 p2 의 128개 위치 전부에서 sx 의 top-1 은 exact 와 같다. llama.cpp 는 #106 에서 exact 와 다르다.

**결론: 동등함이 입증된다.**
- 같은 문맥의 토큰 일치율 99%, logprob 오차 평균 0.015 nat 수준에서 두 엔진은 같은 함수를 계산한다.
- 그 오차는 llama.cpp 가 자기 자신과의 실행 사이에 보이는 흔들림과 같은 크기다.
  - llama.cpp 의 cold·warm 실행은 같은 문맥 174개 위치에서 logprob 이 평균 0.011 nat (최대 0.19) 차이 난다.
  - sx 와 llama.cpp 의 차이는 평균 0.013 nat (자유 생성 공통 구간 147개 위치) ~ 0.015 nat (teacher-forced 384개 위치) 다.
  - exact 기준으로 재면 sx 쪽 오차가 더 작다 (0.0087 vs 0.0143).
- 그러므로 한국어 문장의 자연스러움, 논리, 코드 정확도는 베이스라인과 같은 모델 품질이다.
- 자유 생성이 갈린 지점은 모두 근소 차이 지점이다. 그런 지점에서는 두 엔진 모두 실행마다 결과가 바뀔 수 있다.

### 7.5 개발 중 발견하고 고친 정밀도 문제

- **증상.** sx v1 은 llama.cpp 와 똑같이 모든 활성을 q8_1 로 양자화했다. 이 판에서 p1 의 첫 토큰이 `<|content|>` 대신 `<|think|>` 로 뒤집혀 추론 분기로 갔다.

| p1 #0 의 확률 | P(`<\|content\|>`) | P(`<\|think\|>`) |
|---|---:|---:|
| exact float64 | 99.12% | 0.49% |
| llama.cpp | 80.62% | 18.19% |
| sx v1 (q8_1 attention 입력) | 41.58% | **57.55%** (뒤집힘) |
| **sx v2 (f32 attention 입력)** | **99.29%** | **0.39%** |

- **진단 방법.**
  - exact 기준 구현에 "q8_1 양자화를 넣는 위치" 를 하나씩 켜는 수치 에뮬레이션(`--emulate`)을 넣었다.
  - 레이어별 hidden state 덤프로 sx 와 대조했다.
- **확인된 사실 1.** sx v1 은 자기 설계를 정확히 구현하고 있었다. 레이어 0 에서 에뮬레이션과의 차이가 0.04% 였다.
- **확인된 사실 2.** q8_1 반올림 오차는 sigmoid top-8 라우팅에서 증폭된다. 모든 위치를 q8_1 로 양자화하면 exact 와 비교한 (토큰, 레이어) 라우팅 슬롯의 10–18% 가 달라진다.
- **오차원별 기여** (에뮬레이션, teacher-forced 384 위치):

| q8_1 을 넣은 위치 | top-1 = exact | \|Δlp\| 평균 | KL 평균 |
|---|---:|---:|---:|
| 전부 + f16 KV (= sx v1 설계, llama.cpp 와 같은 산술) | 99.0% | 0.0132 | 0.0016 |
| attention QKV + O 입력만 | 99.0% | 0.0123 | 0.0015 |
| QKV 입력만 | 99.5% | 0.0106 | 0.0010 |
| O 입력만 | 99.7% | 0.0072 | 0.0005 |
| expert 입력만 (gate/up, down) | 98.7% | 0.0095 | 0.0008 |
| head 입력만 | 99.5% | 0.0017 | 0.0000 |
| f16 KV 만 | 99.5% | 0.0035 | 0.0003 |
| **sx v2 설계** (attention 은 f32, 나머지는 q8_1 + f16 KV) | 99.2% | 0.0087 | 0.0007 |

- **수정.** 가장 큰 오차원인 attention 투영의 입력을 f32 로 바꿨다. 가중치는 그대로 Q4_K/Q6_K 다.
- **결과.** 실측 sx v2 는 에뮬레이션 예측(0.0087)과 정확히 같은 평균 오차를 냈다. 최대 오차는 0.869 → 0.169, KL 최대는 0.835 → 0.037 로 줄었다.
- **비용.** decode 약 1.5% (레이어 graph 271 → 316 µs) 다.

---

## 8. 안정성: OOM 과 시스템 먹통 방지

- **VRAM.** 시작할 때 실제 여유 VRAM 을 재서 예산을 짠다.
  - 내역 (ctx 2048): dense 3.06 GiB, KV 0.38 GiB, 작업 버퍼 0.11 GiB, expert 캐시 2.89 GiB.
  - 0.45 GiB 를 남기고 나머지를 expert 캐시에 쓴다. 실행 중에는 새로 할당하지 않는다.
  - 측정된 시스템 전체 peak 는 7483 / 8188 MiB 였다.
  - Windows 화면 출력이 쓰는 몫이 달라지면 캐시 슬롯 수가 그만큼 자동으로 준다.
- **RAM.** expert 캐시는 "사용 가능한 물리 메모리 − 5 GiB" 로 크기를 정한다.
  - `SetProcessWorkingSetSizeEx` 와 `VirtualLock` 으로 고정해 페이지 아웃되지 않는다.
  - 파일 읽기는 `FILE_FLAG_NO_BUFFERING` 이라 OS standby 캐시가 늘지 않는다.
  - 시스템 RAM 사용 peak 는 26.9 / 31.8 GiB 였다. llama.cpp 는 31.6 GiB, 99% 였다.
- **장시간 실행.** 최종 설정으로 한 벤치(3 프롬프트 × cold·warm, 여러 차례), teacher-forced 검증, 채팅 테스트에서 OOM, 크래시, 시스템 응답 없음은 한 번도 없었다.
- **컨텍스트.** ctx 를 넘으면 오류를 돌려주고 멈춘다 (KV 오버런 없음). 채팅 CLI 는 컨텍스트가 차면 `/reset` 을 안내한다.

## 9. 대화형 CLI

```
chat.bat                       (또는: .venv\Scripts\python.exe scripts\chat.py)
```

- 로드는 약 7 s 다. RAM expert 캐시는 자동으로 약 19.6 GiB, VRAM expert 캐시는 2.5 GiB (ctx 4096 기준) 를 잡는다.
- **실시간 tok/s.** 생성 중에는 콘솔 창(탭) 제목이 4 토큰마다 갱신된다. 예: `Solar-Open-100B · 11.62 tok/s · 120 tokens`.
- 답이 끝날 때마다 토큰 수, tok/s, TTFT, prefill 토큰 수를 한 줄로 출력한다.
- 대화를 이어가면 KV 캐시를 재사용해 새로 들어온 토큰만 prefill 한다. 테스트에서 2턴째 TTFT 는 2.3 s 였다.
- 명령:
  - `/reset`: 새 대화
  - `/think`: 추론 모드 (모델의 생각 과정 표시)
  - `/temp X`: 온도 (0 이면 greedy, 기본 0.8 + top-p 0.95)
  - `/max N`: 최대 생성 토큰
  - `/stats`: expert 출처 비율과 NVMe 읽기량
  - `/exit`: 종료
- `Ctrl+C` 는 생성만 중단하고 대화는 유지한다.

실제 실행 기록이다 (`results/chat_demo.txt` 원문 그대로). 기본 샘플링(temp 0.8)에 p1 프롬프트를 넣었다.
입력을 파이프로 넣어서 사용자 입력 줄은 화면에 나타나지 않는다. 입력은 `/max 220`, p1 프롬프트, `/exit` 순서였다.
답은 118 토큰에서 스스로 끝났다 (EOS).

```text
Solar-Open-100B (i1-Q4_K_M) on the sx engine — loading…
loaded in 7.2 s · RAM expert cache 19.6 GiB · VRAM expert cache 2.5 GiB · ctx 4096
/reset 새 대화 · /think 추론 모드 · /temp X 온도 · /max N 최대 토큰 · /stats 통계 · /exit 종료

나 ▸ [max new tokens 220]
나 ▸ Solar ▸ 비 오는 밤, 서울 골목 끝에 자리한 낡은 서점의 문은 오래도록 닫혀 있던 것처럼 삐걱거리며 열렸다. 빗소리는 서점 안으로 스며들어 종이 냄새와 섞여 은은한 향기를 퍼뜨렸다. 문을 열자마자 주인은 조용히 고개를 끄덕이며 말을 건넸다.

"비가 오는 밤엔, 책이 스스로 이야기를 꺼내곤 하죠."

그는 오래된 가죽 의자에 앉아 조용히 미소를 지으며, 빗방울이 창문을 두드리는 소리를 배경으로 속삭였다. 그리고는 조용히 책을 한 권 꺼내어 내게 건넸다. 그 책은 오랫동안 잊혀진 이야기를 담고 있는 듯 보였다.
── 118 tokens · 11.62 tok/s · TTFT 7.04 s (prefill 100 tokens) ──

나 ▸
```

## 10. 재현 방법

벤치와 검증은 서로 겹치지 않게 하나씩 실행한다.

```powershell
# 1단계: 하드웨어 프로파일
bench\src\hwprobe.exe ; bench\src\pciebench.exe ; bench\src\diskbench.exe models\Solar-Open-100B.i1-Q4_K_M.gguf

# 2단계: 베이스라인 (설정 탐색, 최종 t14)
.venv\Scripts\python.exe scripts\sweep_llamacpp.py
.venv\Scripts\python.exe scripts\bench_llamacpp.py --name baseline_t14 --env LLAMA_MOE_CACHE_DIRECT_IO=0 -- `
    -c 2048 -fa on -ctk q8_0 -ctv q8_0 -cmoe -t 16 -lm mmap --moe-cache-mib 2000 --moe-cache-cpu-share 0.9

# 3단계: sx 빌드와 벤치
& engine\build.ps1
.venv\Scripts\python.exe scripts\bench_sx.py --name sx_v2 --cfg ctx=2048

# 검증: exact 기준 구현은 torch 가 있는 Python 이 필요하다 (`-B` 로 바이트코드를 남기지 않음)
<torch-python> -B scripts\ref_exact.py --seqs results\llamacpp\baseline_t14\results.json --run 0 --out results\ref\exact
.venv\Scripts\python.exe scripts\validate_exact.py --sx v2_f32attn --cfg ctx=2048 --out results\validation_exact_v2.json
.venv\Scripts\python.exe scripts\validate_sx.py --ref results\llamacpp\baseline_t14\results.json --sx results\sx\sx_v2\results.json --out results\validation_v2.json
.venv\Scripts\python.exe scripts\tf_pairwise.py v2_f32attn
.venv\Scripts\python.exe scripts\outputs_compare.py sx_v2
.venv\Scripts\python.exe scripts\report_tables.py sx_v2
```

### 주요 파일

| 경로 | 내용 |
|---|---|
| `engine/engine.cpp` | 캐시, 스케줄러, decode·prefill 파이프라인 |
| `engine/gpu_ops.cu` | CUDA 커널 |
| `engine/cpu_ops.cpp` | AVX2/VNNI 커널과 스레드 풀 |
| `engine/dio.cpp` | NVMe 직접 I/O |
| `engine/gguf.cpp` | GGUF 파서 |
| `scripts/sx.py` | Python 바인딩 |
| `scripts/chat.py`, `chat.bat` | 대화 CLI |
| `scripts/ref_exact.py` | float64 기준 구현과 오차원 에뮬레이션 |
| `results/llamacpp/*/results.json`, `results/sx/*/results.json` | 실행별 원자료: 출력 토큰, top-10 logprob, 토큰별 시각, 엔진 카운터 |
| `results/validation_*.json`, `results/tf_pairwise.json`, `results/outputs_compare.md` | 검증 결과 |

---

## 부록 A. 출력 원문 (greedy, 128 토큰)

p0 은 cold 실행을 실었고, p2 는 sx 의 warm 과 cold 를 모두 실었다. 4개 실행 전체 원문은 `results/outputs_compare.md` 에 있다. 아래 원문은 결과 JSON 에서 생성한 그 파일과 글자 단위로 같음을 확인했다.

### p0 ko_logic: "대한민국의 저출산 문제와 수도권 집중 현상이 서로 어떤 악순환을 만드는지 핵심 원인 3가지로 분석해 줘."

**llama.cpp (t14, cold)**

````text
대한민국의 저출산 문제와 수도권 집중 현상은 다음과 같은 3가지 핵심 원인으로 악순환을 형성합니다.  

1. **경제적 부담과 주거 비용 상승**  
   - 수도권 집중으로 주택 가격이 급등하며, 청년층의 결혼 및 출산 계획이 지연됩니다.  
   - 높은 주거비와 교육비 부담은 출산 기피로 이어지며, 이는 다시 인구 감소를 가속화합니다.  

2. **지역 간 불균형 발전**  
   - 수도권 과밀화로 지방 경제가 위축되며, 일자리·교육·의료 인프라가 집중됩니다.  
   - 지방 청년층이 수도권으로 이주하면서 지역 소멸 위기가 심화되고, 이는 국가 전체의 인구 구조 악화를 초래합니다.  

3. **사회적
````

**sx (v2, cold)**: 16번째 토큰(' 형성하고')부터 갈린다.

````text
대한민국의 저출산 문제와 수도권 집중 현상은 다음과 같은 3가지 핵심 원인으로 악순환을 형성하고 있습니다. 첫째, 수도권 과밀화로 인한 주거비·생활비 상승이 출산 의욕을 저하시키는 동시에, 지방 소멸 위기가 심화되면서 청년층이 수도권으로 추가 유입되는 구조적 문제가 발생합니다. 둘째, 수도권 집중으로 인한 일자리·교육·의료 등 사회 인프라의 불균형이 심화되며, 이는 지방 청년들의 수도권 이주를 촉진하고 지역 경제 약화를 가속화합니다. 셋째, 이러한 악순환이 지속될 경우 국가 전체의 인구 감소와 지역 간 격차가 확대되어 장기적으로 경제 성장 잠재력 약화와 사회 시스템 붕괴 위험을 초래합니다. 특히 2025년 기준 합계출산율 0.7
````

### p1 ko_story: "비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘."

**llama.cpp 와 sx 의 cold·warm 4개 실행이 모두 128 토큰까지 같다.** 모델이 greedy 에서 프롬프트를 되풀이한다.

````text
비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘.

비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가
````

### p2 code_lru: "파이썬으로 고정 크기 LRU 캐시를 표준 라이브러리 없이 직접 구현하고, 각 메서드의 시간복잡도를 한국어로 설명해 줘."

**llama.cpp (t14, cold)**

````text
# 고정 크기 LRU 캐시 구현 (Python)

다음은 표준 라이브러리 없이 직접 구현한 고정 크기 LRU 캐시입니다. `OrderedDict`를 사용하지 않고 이중 연결 리스트를 직접 구현하여 LRU 캐시를 구현했습니다.

```python
class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key -> Node
        self.head = Node(0, 0)  # 더미
````

**sx (v2, warm)**: llama.cpp cold 와 106 토큰까지 같고, 106번째에서 exact 1위인 ' {}\n' 을 골랐다.

````text
# 고정 크기 LRU 캐시 구현 (Python)

다음은 표준 라이브러리 없이 직접 구현한 고정 크기 LRU 캐시입니다. `OrderedDict`를 사용하지 않고 이중 연결 리스트를 직접 구현하여 LRU 캐시를 구현했습니다.

```python
class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.head = Node(0, 0)  # 더미 헤드 노드
        self.tail =
````

**sx (v2, cold)**: 1번째 토큰에서 '다음은' 을 골랐다 (exact 확률 23.9%, 1위 '#' 은 28.9%).

````text
다음은 파이썬으로 표준 라이브러리 없이 직접 구현한 고정 크기 LRU 캐시입니다. 각 메서드의 시간복잡도를 한국어로 설명하겠습니다.

```python
class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key: value
        self.usage = []  # 사용 순서 기록 (가장 최근 사용 항목이 끝에 위치)

    def get(self, key: int) -> int:
        if key in self.cache:
            # 해당 키의 위치를 usage 리스트에서 찾아 끝으로 이동
            self.usage.remove(key)
            self.usage.append(key)
            return
````
