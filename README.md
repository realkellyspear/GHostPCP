![GHostPCP V2.0.0 — GPU Hosted Pure Concentrated Personality](GHostPCP%20Promo/github_banner_v2.jpg)

# GHostPCP

**GPU Hosted Pure Concentrated Personality**  
*Break Your AI Out of the Cloud and Onto Your Own Hardware*

**By [Wilde Mind Press](https://wildemindpress.com)** · [GHoSt Suite (`ghost.wildemindpress.com`)](https://ghost.wildemindpress.com) · [Latest Windows Release (`GHostPCP-v2.0.0-win64.zip`)](https://github.com/realkellyspear/GHostPCP/releases/latest) · [Contact (`info@wildemindpress.com`)](mailto:info@wildemindpress.com)

GHostPCP is a standalone, local-first desktop and mobile-paired AI workbench for Windows—built for anyone who wants private, offline AI that actually remembers your work across sessions. Spin up a dedicated workspace from scratch for a **Coding Partner**, **Author / Writing Assistant**, **Research Aid**, **Daily Private Assistant**, or custom role that builds searchable Markdown memory over time—**or** bring years of exported history from **OpenAI ChatGPT**, **Google Gemini**, **Anthropic Claude**, **xAI Grok**, **Character.AI**, and local documents (`.pdf`, `.txt`, `.md`) to continue an existing AI persona locally.

Mount almost any local `.gguf` text or **Vision (`mmproj`)** model on your own GPU or CPU, talk hands-free with zero-VRAM offline voice dictation and local speech output, opt into live **Web Search & URL Reading** only when you flip it on, and pair your phone in seconds from one self-contained executable—no Docker, Python environment, or cloud subscription required.

![GHostPCP v1.5.0 desktop interface](assets/hero_ghostpcp.png)

> **Just want to run it on Windows? (No Python, Docker, or coding required)**
> 1. **[Download the latest Windows app (`GHostPCP` `.zip`)](https://github.com/realkellyspear/GHostPCP/releases/latest)** — unzip and double-click `GHostPCP.exe`.
> 2. **[Watch the walkthrough on YouTube](https://youtu.be/qllan5JFyHU)** — see setup, RAG memory, and local voice in action.
> 3. **Migrating a ChatGPT, Gemini, Claude, or Grok archive?** Slice it free at **[ghosted.wildemindpress.com](https://ghosted.wildemindpress.com)** · Read **[The GHOSTED Protocol Preprint (Zenodo)](https://zenodo.org/records/24843399)**.

---

## Two Ways to Start (No Exports Needed)

Most local AI apps forget everything the moment you close the chat window, or turn conversations into rigid *"According to Document 4..."* textbook lookups. GHostPCP gives every AI persona or role its own isolated second-brain folder (`pcp_data/personas/<id>/`) backed by plain Markdown files you own forever.

1. **Start Blank With Any Role, Job Title, or Character (`[ PERSONAS ] → + NEW AI PERSONA`):**
   - No export files required. Create a blank workspace in seconds and name it **Author**, **Coding Partner**, **Research Assistant**, **Worldbuilder**, **Chatbot**, or a custom companion.
   - As you talk, save key facts, and hit **SAVE & CLEAR** or **Start New Chat**, GHostPCP automatically builds searchable `ghost_pcp_*.md` memory volumes, captures session **Continuity Notes**, and recalls prior sessions naturally with exact temporal awareness.
2. **Or Import Your Existing AI Archives & Documents (`[ ARCHIVE ]`):**
   - Already have conversations stored in cloud platforms? Drop **OpenAI ChatGPT** (`.zip` / `conversations.json`), **Google Gemini Takeout** (`MyActivity.json` / `MyActivity.html`), **Anthropic Claude** (`conversations.json`), **xAI Grok**, **Character.AI**, or `.pdf` / `.txt` / `.md` files straight into **[ ARCHIVE ]**.
   - GHostPCP auto-detects the source format, deduplicates repeated conversations, strips canned corporate refusals (*"As an AI language model..."*), preserves original message timestamps (`USER [YYYY-MM-DD HH:MM:SS]:`), and indexes everything into your local **BGE + BM25 hybrid index** (`BAAI/bge-small-en-v1.5`).

---

## Why GHostPCP Exists & What It Does

![Why GHostPCP](GHostPCP%20Promo/why_gpcp.png)

1. **Universal Local GGUF Engine, Vision (`mmproj`) & Smart Preflight (`[ CONFIG ]`)**: Run dense, MoE, sliding-window, hybrid SSM, vision, and split-GGUF models across CUDA, Vulkan, Metal, and CPU fallback with automatic OOM recovery, DRY anti-loop sampling, and live Hugging Face keyword search.

   <details>
   <summary><strong>Engine architecture, VRAM preflight &amp; Hugging Face specs</strong></summary>

   - **Broad Architecture & Hardware Support**: Runs dense models, MoE models, sliding-window attention (`gpt-oss`, Gemma 2/3/4, Mistral), hybrid SSM/attention architectures (`qwen3.5` / `qwen35moe`, Mamba), fused QKV models, and multi-part split GGUFs (`-00001-of-0000N.gguf`) across **NVIDIA CUDA**, **Vulkan** (AMD/Intel), **Apple Metal**, multi-GPU rigs, and **CPU + system RAM** fallback—plus automatic physical CPU core detection (`12` physical vs `24` SMT threads on Zen 5, etc.).
   - **VRAM Preflight & Automatic OOM Recovery**: Reads GGUF tensor metadata across all files before loading, budgets attention KV + hybrid SSM recurrent state, steps KV cache **`F16 → Q8_0 → Q4_0`** (and keeps KV in RAM via `offload_kqv=False` on ultra-tight GPUs) before dropping GPU layers, credits currently resident VRAM when previewing model swaps (**CHECK FIT**), and automatically steps down GPU layers / flash-attn / RAM fallback on OOM instead of crashing load.
   - **Per-Persona Brains, Swappable LoRA Cartridges (`ghost_models/loras/`), Auto-Mount, Vision, DRY Anti-Loop & Reasoning Normalization**: Assign both a preferred base GGUF and a lightweight **LoRA GGUF cartridge** (`preferred_lora` + `lora_scale`) per persona, validate LoRA architecture + exact tensor shapes before mounting (with safe base-model fallback if incompatible), auto-mount on startup or persona switch, attach or paste (`Ctrl+V`) images via `llama.cpp` MTMD (`mmproj`), tame phrase loops in long chats or fine-tunes with a native **DRY (Don't Repeat Yourself)** sequence-aware penalty slider (`[ CONFIG ]`), toggle Memory Retrieval (RAG) and System Prompts independently for raw fine-tune testing, normalize `<think>`, `<thought>`, `[THINK]`, and OpenAI Harmony (`<|channel|>analysis` / `final`) reasoning blocks cleanly across chat, TTS, and logs, inspect live `prefill`, `tok/s`, `ctx %`, and `VRAM` telemetry, or search and download single and split GGUFs directly from Hugging Face with HTTP `Range` `.part` resume and magic-header validation.

   </details>

2. **Built-In Get GHoSTeD Persona & Author Style Foundry (`[ GET GHOSTED ]`)**: End-to-end 3-step studio right inside GHostPCP—feed chat exports or books/PDFs/notes (**Author Style Mode**) into instant RAG memory + `training_data.jsonl` / `dpo_candidates.jsonl` staging, choose your hardware-recommended training door (**Unsloth Desktop** direct GGUF LoRA or **Google Colab**), and snap finished LoRA or full `.gguf` brains straight onto your persona.

3. **Persistent Second-Brain Memory, Temporal Grounding & Zero-Loss Overflow (`[ MEMORIES ]`)**: Local hybrid BGE + BM25 recall with exact relative timestamps, automatic context-overflow saving, Core Facts, Continuity Notes, bookmarked Threads, and portable `.zip` backups.

   <details>
   <summary><strong>Temporal grounding, overflow protection &amp; memory tools</strong></summary>

   - **Temporal Awareness**: Injects the local date (`TEMPORAL ANCHOR`) and exact relative ages (`Yesterday · 2026-11-24`, `1 year, 5 months ago · 2025-06-05`) on retrieved memory chunks, applying gentle recency tie-breaking while still letting directly relevant older memories win cleanly.
   - **Zero-Loss Context Overflow Protection**: When long sessions approach your context limit (warning badge at `>= 85%`), older overflowing turns automatically save into the active persona's `ghost_pcp_*.md` archive (deduplicated against later **SAVE & CLEAR** calls).
   - **Structured Second-Brain Tools**: Store **Core Facts & People** with relationship aliases (e.g., linking *"Alex"* to *"my brother"*) and in-place editing, capture evolving **Continuity Notes** automatically on **SAVE & CLEAR**, bookmark and reload named **Threads**, edit individual `ghost_pcp_*.md` volumes with automatic backups, and export or restore any persona as a single **`.zip` backup bundle**.

   </details>

4. **Global & Per-Persona Profiles With Prompt Guardrails (`[ PROFILE ]`)**: Set your default name and preferences once across every persona while keeping prompt injections lean for local 8B to 14B models.

   <details>
   <summary><strong>Global profile controls &amp; 500-character prompt budget</strong></summary>

   - Set your default user name once and 1-click **Apply to All AI Personas** (your name, read-aloud voice, or preferred GGUF model), or switch between AI profiles via dropdown to fine-tune individual personas.
   - Built-in character budgets and live counters (`500` chars) on prompt-injected personality notes keep local 8B–14B models focused, coherent, and free of context-bloat confusion, directing detailed facts to **Core Facts** where retrieval stays sharp.

   </details>

5. **Customizable Workspace, Four Signature Themes & System Info (`[ SETTINGS ]` & `[ INFO ]`)**: Collapsible sidebar, four live color themes, dual SVG icon styles, and 1-click system diagnostics and path copy tools.

   <details>
   <summary><strong>Themes, icon styles &amp; diagnostics details</strong></summary>

   - **Collapsible Sidebar & 4 Built-In Themes**: Switch live between **Wilde Neon** (default purple & magenta dark), **Phosphor & Copper** (retro phosphor lab dark), **Velvet Nocturne** (smoked plum & champagne gold dark), and **Studio Paper** (clean daylight light mode), paired with **Signature Glossy** or **Minimal Monochrome** SVG icon sets.
   - **System Diagnostics & Local Folder Paths (`[ INFO ]`)**: Inspect runtime version, GPU VRAM headroom, loaded model telemetry, 1-click copy buttons for every local file/folder path, GPL-3.0 licensing, and Wilde Mind Press links.

   </details>

6. **Two-Way Local Voice (`[ MIC ]`, Pocket TTS ONNX & External OpenAI TTS API) + Phone Tunnel (`[ PHONE ]`)**: Offline zero-VRAM speech dictation, CPU neural voice cloning via Kyutai Pocket TTS ONNX (or external OpenAI-compatible TTS), and 1-click encrypted Cloudflare HTTPS mobile pairing.

   <details>
   <summary><strong>Voice engines &amp; encrypted mobile pairing details</strong></summary>

   - Dictate hands-free offline with **`[ MIC ]`** powered by bundled **Whisper-Base.en int8 ONNX** (`0 GB` GPU VRAM — works with desktop mics via `sounddevice` and HTTPS phone browsers).
   - Listen to replies using built-in **Kyutai Pocket TTS ONNX** (`0 GB` GPU VRAM — bake a custom `.npy` neural voice clone from any clean 5–28s audio sample on CPU into `pocket_models/voices/`), or connect an optional external **OpenAI-compatible TTS server** (such as **VoiceStudio** on `http://127.0.0.1:3900` over HTTP REST). Pocket TTS code is MIT-licensed and weights are CC-BY-4.0 (Kyutai); users are solely responsible for having permission to clone any voice sample they upload.
   - Open **[ PHONE ]** to scan a QR code for live-synced remote mobile chat through a 1-click encrypted Cloudflare HTTPS Quick Tunnel gated by a 192-bit pairing token.

   </details>

7. **Opt-In Live Web Search & URL Reader (`WEB: OFF / ON`)**: Strictly OFF by default for air-gapped privacy, with SSRF-protected link reading and DuckDuckGo, Wikipedia, SearXNG, Brave, or Tavily search when flipped ON.

   <details>
   <summary><strong>Web search providers &amp; SSRF protection</strong></summary>

   - Strictly **OFF by default** for 100% air-gapped offline privacy. Flip **`WEB: ON`** in the chat bar to let your AI read pasted `http(s)://` links or search the web via DuckDuckGo/Wikipedia (no API key needed), self-hosted SearXNG, Brave, or Tavily with clickable source chips and SSRF protection against local network addresses.

   </details>

---

## See It in Action

<p align="center">
  <a href="https://youtu.be/qllan5JFyHU" target="_blank" rel="noopener noreferrer">
    <img src="https://img.youtube.com/vi/qllan5JFyHU/maxresdefault.jpg" alt="Watch the GHostPCP v1.5.0 demo on YouTube" width="720" style="max-width: 100%;">
  </a>
  <br>
  <a href="https://youtu.be/qllan5JFyHU" target="_blank" rel="noopener noreferrer"><strong>▶ Watch the GHostPCP v1.5.0 Demo on YouTube</strong></a>
</p>

**Engine & Model Config (`[ CONFIG ]`): Vision (`mmproj`), Gemma 4 Preflight, DRY Anti-Loop & Fine-Tune Toggles**

<img src="assets/engine_config.png" alt="GHostPCP v1.5.0 engine config, Gemma 4 preflight, DRY anti-loop slider, and fine-tune toggles" width="720">

**Synced Mobile Controls (`[ CONFIG ]` on Phone): Samplers, DRY Anti-Loop & Fine-Tune Toggles**

<img src="assets/phone_config.png" alt="GHostPCP v1.5.0 mobile config showing DRY anti-loop penalty and fine-tune toggles" width="320">

**Local Console Boot Banner (Run from Python Source / Headless API)**

<img src="assets/cute_terminal.png" alt="GHostPCP local terminal startup banner" width="640">

---

## Folder Layout

```text
GHostPCP/
  GHostPCP.exe                 Standalone Windows desktop application (built locally)
  ghost_pcp.py                 FastAPI + llama.cpp server, vision, preflight, LoRA loader, TTS/STT & sync engine
  ghosted_foundry.py           Get GHoSTeD V2 persona slicer, Author Style Mode & DPO bouncer
  pcp_ingest.py                Universal importer (ChatGPT, Gemini, Claude, Grok, Character.AI, docs)
  pcp_retrieval.py             Hybrid BGE-small-en-v1.5 (Safetensors+NumPy) + BM25 + temporal indexer
  pcp_web.py                   Opt-in web search (DDG/Wikipedia/SearXNG/Brave/Tavily) & SSRF-safe URL reader
  persona.py                   Grounding prefix, core facts/aliases formatter & filter defaults
  pocket_tts_engine.py         Built-in Kyutai Pocket TTS ONNX voice cloning & synthesis (0 VRAM)
  ghost_pcp.html               Desktop & mobile-responsive UI (Foundry, Themes, Icons, Vision, Memories, Mic)
  build_pcp.py                 PyInstaller executable + per-backend DLL stager
  package_release.py           Zero-data release zip packager & sample export generator
  tests/test_pcp.py            Automated unit & FastAPI TestClient regression suite
  ghost_models/                Place your local .gguf (single or split) & mmproj vision files here
    loras/                     Swappable LoRA GGUF brain cartridges
    README.md
  pocket_models/               Kyutai Pocket TTS ONNX graphs & baked custom voice clones (voices/*.npy)
    README.md
  stt_model/                   Bundled offline Whisper-Base.en int8 ONNX STT model (0 VRAM)
  pcp_data/                    Generated persona folders, ghost_pcp_*.md volumes & embeddings.npz (git-ignored)
  assets/                      App icons and branding assets
```

---

## Architecture Highlights for Contributors

- **Zero-PyTorch Runtime Footprint**: Semantic embeddings (`BAAI/bge-small-en-v1.5`) run directly via `safetensors.numpy` + `tokenizers` + multi-threaded NumPy SGEMM (matching PyTorch SentenceTransformers to `0.999999+` cosine similarity) alongside `onnxruntime` CPU Whisper STT, keeping `GHostPCP.exe` lean and leaving 100% of GPU VRAM available for `llama.cpp`.
- **Single-File Native Frontend & OpenAI-Compatible Backend**: Exposes `/v1/chat/completions`, `/v1/models`, `/v1/preflight`, `/v1/load`, `/v1/personas/*`, `/v1/pcp/*`, `/v1/tts`, `/v1/stt`, and `/v1/info` from a self-contained FastAPI + PyWebView desktop server synced live with mobile clients.
- **Explicit Hardware & Concurrency Guards**: `EngineState` atomic generation/load leases prevent mid-stream unload/reset/persona races; `gguf` tensor-index inspection runs before native model allocation and falls back cleanly on OOM.

---

## Quick Start

> **Important:** Imports append volumes by default. If you select **Replace
> existing archive volumes**, the app backs up existing volumes to
> `pcp_data/backups/` before replacing them. Keep your own backup of the entire
> `pcp_data` folder, too. To keep fictional and personal memories separate,
> try the sample in a separate, clean installation.

### Option A: Download the Standalone Windows Release (Recommended)
1. Download and extract **[`GHostPCP-v2.0.0-win64.zip` (latest release)](https://github.com/realkellyspear/GHostPCP/releases/latest)** from Releases.
2. Double-click **`GHostPCP.exe`** — drop your own `.gguf` (single or split) and optional vision `mmproj*.gguf` files into `ghost_models/`, or download models directly inside **[ CONFIG ] → Get More GGUF Models**.
3. Pick how you want to start:
   - **Start fresh without exports:** Click **[ PERSONAS ] → + NEW AI PERSONA** (give it any name or job title like *Author*, *Coding Partner*, or *Chatbot*), or just mount a model and chat in the default workspace.
   - **Import existing history:** Drop an export (ChatGPT, Google Gemini Takeout, Claude, Grok, Character.AI, `.pdf`, `.txt`, `.md`, or `sample_chatgpt_export.zip`) into **[ ARCHIVE ]**.
4. In **[ CONFIG ]**, select your model and click **MOUNT** (on future launches, GHostPCP auto-mounts your active persona's preferred model or last-used model automatically).
5. Use **[ PROFILE ]** to set your default name or apply preferences across all AI personas, **[ MEMORIES ]** to manage Core Facts / Threads / Markdown volumes, and **[ SETTINGS ]** to pick your theme, icon style, voice engine (`Pocket TTS ONNX` or external `VoiceStudio`/OpenAI TTS), or live web search options.
6. *(Optional)* Click **[ PHONE ]** and scan the QR code to pair your phone through a 1-click encrypted Cloudflare HTTPS Quick Tunnel.
7. Responses stream as they are generated. Click **Stop** on the active response (or the red **STOP** composer button) to interrupt generation cleanly.

### Option B: Run from Python Source
Install **Python 3.11** (recommended; 3.10–3.12 supported) and dependencies, and supply your own GGUF model (set `GHOST_BACKEND=cuda|vulkan|cpu` to override hardware backend auto-detection, or `GHOST_NO_AUTOLOAD=1` to skip startup auto-mount). The first run may need an internet connection to download the embedding or Pocket TTS ONNX assets if not already bundled; GGUF model weights and custom voice `.npy` clones are not included. Users are solely responsible for having permission to clone any voice sample they upload.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe ghost_pcp.py
```

Run headless (API + Web UI without opening the desktop window):
```powershell
& .\.venv\Scripts\python.exe ghost_pcp.py --api-only
```

Run the automated test suite:
```powershell
& .\.venv\Scripts\python.exe -m unittest tests/test_pcp.py -v
```

### Try the Fictional Sample

Download [`sample_chatgpt_export.zip`](examples/sample_chatgpt_export.zip) and
import it into a clean installation using **[ ARCHIVE ]**. This small, fictional
ChatGPT-format export lets you try the archive workflow without using personal data.
After mounting a model, try asking:

- "What is our callsign and the golden rule on the Station 9 observation deck?"
- "What happened during the Europa relay blackout?"

The sample is not a benchmark: responses can vary and may contain errors.
Later imports append to the sample unless you select **Replace existing archive
volumes**.

---

## Building `GHostPCP.exe` from Source

```powershell
& .\.venv\Scripts\python.exe build_pcp.py
```

---

## Privacy & Security

- Your archive volumes (`pcp_data/ghost_pcp_*.md`, `pcp_data/personas/`), vector index (`embeddings.npz`), models (`*.gguf`), and settings (`ghost_pcp_settings.json`) are excluded by `.gitignore`. Check what you stage before committing; ignore rules are not a guarantee against uploading private data.
- Desktop loopback (`127.0.0.1`) works offline automatically. Remote phone access uses an optional 1-click encrypted Cloudflare HTTPS Quick Tunnel gated by a 192-bit cryptographic pairing token embedded in the QR code link (`/#<token>`). You can stop the tunnel or rotate the pairing code at any time in **[ PHONE ]**.
- Cloudflare Quick Tunnel is optional and routes encrypted traffic through Cloudflare's external service. Keep your pairing link private and rotate it if exposed. Model and dependency downloads also require internet access.

---

## About Wilde Mind Press

GHostPCP, **[GHoSt Terminal](https://github.com/realkellyspear/ghost-terminal)**, and **[Get GHoSTeD](https://github.com/realkellyspear/resurrection-portal)** are created and published by **[Wilde Mind Press](https://wildemindpress.com)**, building private, hardware-first local AI tools you actually own.

- GHoSt Suite: [https://ghost.wildemindpress.com](https://ghost.wildemindpress.com)
- Contact & Feedback: [info@wildemindpress.com](mailto:info@wildemindpress.com)
- Issues & Releases: [https://github.com/realkellyspear/GHostPCP](https://github.com/realkellyspear/GHostPCP)

## License

GHostPCP's application code is licensed under the **GNU General Public License
v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE). The standalone
Windows release includes its first-party corresponding source in the `source/`
directory, including the application, UI, and build scripts.

The release also bundles third-party components and models under their own
licenses; those retain their original terms. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

***

### WILDE MIND PRESS // THE CLOUD IS A CAGE. WE BUILD THE BUNKER.

**Hub & Tools**
[Wilde Mind Press](https://wildemindpress.com) | [GHoSt Suite](https://ghost.wildemindpress.com) | [GET GHOSTED](https://ghosted.wildemindpress.com)

**Open Source Repositories**
[GHostPCP](https://github.com/realkellyspear/GHostPCP) | [GHoSt Terminal](https://github.com/realkellyspear/ghost-terminal) | [Resurrection Portal (GET GHOSTED)](https://github.com/realkellyspear/resurrection-portal)

**Dispatches & Socials**
[Substack](https://substack.com/@wildemindpress) | [Medium](https://medium.com/@realkellyspear) | [X](https://x.com/realkellyspear) | [LinkedIn](https://www.linkedin.com/in/realkellyspear)

**Direct Contact**
General: [info@wildemindpress.com](mailto:info@wildemindpress.com) | Kelly Spear: [kellyspear@wildemindpress.com](mailto:kellyspear@wildemindpress.com)
