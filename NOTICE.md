# Third-party notices

Solar-Tiered-MoE is an independent inference engine for Upstage's Solar-Open-100B. Upstage does not sponsor or endorse this project. The [MIT license](LICENSE) covers the project's original engine and tooling.

## Upstage chat formatting

[Upstage's model card](https://huggingface.co/upstage/Solar-Open-100B#license) places its code, including Jinja templates and JSON files, under [Apache License 2.0](licenses/Apache-2.0.txt).

[scripts/prompts.py](scripts/prompts.py) adapts the provider prompt and chat format from the [Solar-Open-100B chat template](https://huggingface.co/upstage/Solar-Open-100B/blob/1f591439b14055004d1a5d1a975608953a022fea/chat_template.jinja). This project implements the formatting in Python, fixes the date for reproducible comparisons, defaults to low reasoning effort and encodes user text separately from control tokens. Some replay inputs contain the resulting prompt as token IDs. The upstream template and tokenizer files are not bundled.

## Model weights

The [Upstage Solar License](https://huggingface.co/upstage/Solar-Open-100B/blob/main/LICENSE) applies to the [original weights](https://huggingface.co/upstage/Solar-Open-100B) and is identified by the [tested GGUF distributor](https://huggingface.co/mradermacher/Solar-Open-100B-i1-GGUF). This repository distributes neither weights nor a derivative AI model. The engine's MIT license does not cover those weights.

## ggml and llama.cpp

Copyright (c) 2023-2026 The ggml authors

The [ggml MIT notice](licenses/ggml-MIT.txt) covers the ggml CUDA routines reflected in [engine/gpu_ops.cu](engine/gpu_ops.cu) and excerpts of the llama.cpp documentation encoded in the [T4 test stream](results/stress/streams/T4_long_prompt.json). The corresponding upstream release is [llama.cpp b13683](https://github.com/ggml-org/llama.cpp/tree/b13683).
