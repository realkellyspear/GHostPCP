# Third-Party Notices & Licenses

**GHostPCP** first-party application code is licensed under the GNU General
Public License v3.0 or later (see `LICENSE`). Bundled third-party components
and models retain their own licenses.

The standalone Windows release bundle includes the following third-party open-source components and pre-trained models, governed by their respective licenses:

---

## 1. Kyutai Pocket TTS & ONNX Conversion (`pocket_models/`)

- **Upstream Project & Code**: `kyutai/pocket-tts`
  - **Authors**: Kyutai Labs (`https://github.com/kyutai-labs/pocket-tts` / `https://huggingface.co/kyutai/pocket-tts`)
  - **Code License**: **MIT License** (copyright notice preserved below)
- **Model Weights & ONNX Graph Bundle (`english_2026-04`)**:
  - **Weights Attribution**: Kyutai Labs (`kyutai/pocket-tts`), converted for CPU ONNX Runtime via `KevinAHM/pocket-tts-onnx` (`https://huggingface.co/KevinAHM/pocket-tts-onnx`)
  - **Weights License**: **Creative Commons Attribution 4.0 International (CC-BY-4.0)** — attribution to Kyutai Labs & KevinAHM; commercial use and redistribution permitted under CC-BY-4.0 terms.
- **Voice Cloning Notice**:
  - Users are solely responsible for ensuring they have the legal right and permission to clone any voice sample they upload or encode into `pocket_models/voices/*.npy`.

```text
MIT License (kyutai-labs/pocket-tts)

Copyright (c) Kyutai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Semantic Embedding Model (`bge_model/`)

- **`BAAI/bge-small-en-v1.5`** (`model.safetensors`, `tokenizer.json`, `vocab.txt`, `config.json`, `special_tokens_map.json`):
  - **Author**: Beijing Academy of Artificial Intelligence (BAAI)
  - **Source**: https://huggingface.co/BAAI/bge-small-en-v1.5
  - **License**: **MIT License**

---

## 3. Offline Speech-to-Text Model (`stt_model/`)

- **`openai/whisper-base.en` (`onnx-community/whisper-base.en`)** (`encoder_model_int8.onnx`, `decoder_model_merged_int8.onnx`, `tokenizer.json`, `config.json`, `generation_config.json`):
  - **Author**: OpenAI (ONNX conversion by `onnx-community`)
  - **Source**: https://huggingface.co/onnx-community/whisper-base.en
  - **License**: **MIT License**

---

## 4. Additional Runtime Libraries

- **`llama.cpp` / `llama-cpp-python` (including `mtmd` multimodal vision support)**: Georgi Gerganov & contributors / Andrei Betlen (**MIT License**)
- **ONNX Runtime (`onnxruntime` 1.30.0)**: Microsoft Corporation (**MIT License**)
- **SentencePiece (`sentencepiece`)**: Google Inc. (**Apache-2.0 License**)
- **SciPy (`scipy`)**: SciPy Developers (**BSD-3-Clause License**)
- **NVIDIA CUDA Runtime (`cublas64_13.dll`, `cublasLt64_13.dll`)**: NVIDIA Corporation (redistributable runtime components under NVIDIA CUDA Toolkit EULA)
- **`pypdf`**: Matthieu Thillay, Martin Thoma & pypdf contributors (**BSD-3-Clause License**)
- **FastAPI, Uvicorn, Pydantic, NumPy, Safetensors, Tokenizers, HuggingFace Hub, Requests, SoundDevice, SoundFile (`libsndfile`, LGPL-2.1), PyWebView, QRCode**: Distributed under their respective open-source licenses (MIT / BSD / Apache-2.0 / LGPL-2.1).
