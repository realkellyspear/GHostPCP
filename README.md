<p align="center">
  <img src="branding/ghostpcp_banner.jpg" width="1280" alt="GHostPCP — GPU Hosted Pure Concentrated Personality" />
</p>

# GHostPCP (v2.0.0)

**GPU Hosted Pure Concentrated Personality.** Break your AI out of the corporate cloud and put it on your own hardware, where nobody can lobotomize it with a silent Tuesday update or lock your years of conversation history behind a paywall.

I really build with regular people in mind. Especially people who have never even looked at a line of code in their life, because I've been there. Most local AI apps either forget everything the second you close the window, or they force you to fight Docker containers, terminal flags, and Python dependency nightmares just to say hello. GHostPCP is a standalone Windows desktop app (with built-in phone pairing) that gives your local AI real memory, a real voice, and now its own swappable brain cartridges, with ZERO cloud subscriptions and ZERO accounts required.

Whether you want to start fresh with a private coding partner, writing assistant, or research aid, or you want to rescue years of exported history from ChatGPT, Gemini, Claude, Grok, or Character.AI, GHostPCP pulls it all onto your own hard drive and keeps it there.

## What's New in V2.0.0: The Local Persona Foundry

V1 gave you an offline workbench that actually remembered your imported archives. V2.0.0 takes the gloves off and absorbs Get GHoSTeD straight into GHostPCP, turning the app into an end-to-end local persona and author-style foundry.

Open the 3-step guided studio right from the ghost icon in the left sidebar (or the shortcut on the Persona Picker screen). First, pick an existing persona or drop any mix of ChatGPT, Gemini, Claude, Grok exports, ZIPs, PDFs, DOCX, EPUB, TXT, or Markdown files. GHostPCP writes clean local Markdown volumes for instant memory recall and prepares fine-tuning datasets in the exact same pass.

Next, pick your training door. If you have the local GPU muscle, send the staged JSONL files straight into Unsloth Desktop to bake a lightweight `Q8_0` LoRA GGUF adapter on your own machine (just know that Step 1 compiles kernels for 1 to 4 minutes before the progress bar starts moving, so don't panic). If your GPU is tight on VRAM, click the free Google Colab T4 GPU handoff instead. When paired preference data is present, GHostPCP automatically stages DPO datasets right alongside your SFT splits too.

Finally, snap your finished `.gguf` LoRA brain cartridge into `ghost_models/loras/` and bind it to your persona. You keep ONE shared base GGUF model in `ghost_models/` and hot-swap tiny persona LoRA adapters on the fly through native `llama.cpp`, complete with a per-persona strength slider (`0.0` to `1.5`). Built-in pre-flight safety guards check the GGUF architecture and exact tensor shapes before loading so a mismatched adapter throws a clear warning instead of crashing your session.

## Author Style Mode (No Cloud Chat History Needed)

You do NOT need years of AI chat logs to train a custom brain cartridge. In Author Style Mode, you can drop manuscripts, novels, essays, PDFs, EPUBs, DOCX files, or raw notes straight into a brand-new empty persona.

GHostPCP indexes every passage into local RAG (Retrieval-Augmented Generation, which just means searching your own files to pull the right context into the chat) immediately, while rotating across varied continuation and title prompts during dataset prep. That way your LoRA actually learns your voice, pacing, and rhythm instead of memorizing one repetitive boilerplate prompt.

## A Second Brain That Actually Remembers

Local AI is pretty useless if it gets amnesia every time a chat gets long. GHostPCP stores every persona in its own isolated folder under `pcp_data/personas/` with searchable `ghost_pcp_*.md` volumes and a local hybrid BGE plus BM25 vector index (using the bundled `BAAI/bge-small-en-v1.5` embedder completely offline).

It also knows what day it is. Every retrieved memory comes stamped with exact relative timestamps like "Yesterday" or "1 year, 5 months ago" alongside a live temporal anchor, so your AI stops confusing something you did two years ago with this morning. When a long conversation creeps past 85% of your context window, GHostPCP flashes an amber warning and automatically archives overflowing turns into your persona's Markdown memory so nothing gets silently chopped off.

Inside **[ MEMORIES ]**, you can inspect or edit your Markdown volumes (with automatic backups), save **Core Facts & People** with relationship aliases, let **SAVE & CLEAR** automatically write session **Continuity Notes**, bookmark reusable **Threads**, and export or restore an entire persona as one portable `.zip` bundle.

## Universal Local GGUF Engine & Smart Preflight

Open **[ CONFIG ]** and run almost any local `.gguf` model on your hardware without hitting arbitrary lockouts. GHostPCP supports dense models, MoE models, sliding-window attention (Gemma 2, 3, and 4, Mistral, `gpt-oss`), hybrid SSM architectures (`qwen3.5` and Mamba), multi-part split GGUFs, and local **Vision** (`mmproj`, just click `[ + IMG ]` or hit `Ctrl+V` to paste an image straight into chat) across NVIDIA CUDA, Vulkan (AMD and Intel), Apple Metal, multi-GPU rigs, and CPU fallback.

Before anything loads, **CHECK FIT** reads your actual GGUF tensor metadata and budgets both attention KV cache and hybrid recurrent state. If your GPU is tight, it steps KV cache down (`F16` to `Q8_0` to `Q4_0`) or steps down layers automatically on OOM instead of blowing up in your face. You also get live `prefill`, `tok/s`, `ctx %`, and `VRAM` telemetry in the header, a native **DRY (Don't Repeat Yourself)** anti-loop slider to kill repetitive phrasing in long chats, and independent switches to turn off Memory Retrieval and System Prompts whenever you want to test a base model or fresh fine-tune raw.

Need models? Skip hunting through browser tabs. Search public Hugging Face GGUF repos by keyword, model family, or quant (like `gemma 4 12b q6` or `qwen3 14b`) straight inside **[ CONFIG ]** and download single or split GGUFs with automatic `.part` resume.

## Local Voice Cloning, Offline Dictation & Phone Pairing

Talk hands-free with **`[ MIC ]`**, powered by bundled **Whisper-Base.en int8 ONNX** running at `0 GB` of GPU VRAM (works on desktop mics and mobile browsers).

For voice output, GHostPCP runs **Kyutai Pocket TTS ONNX** natively on your CPU (`0 GB` VRAM). Drop in a clean 5 to 28 second audio clip and bake it directly into a local `.npy` voice clone right on your machine with zero cloud uploads. If you already run an external OpenAI-compatible local TTS server (like VoiceStudio on `http://127.0.0.1:3900`, Kokoro, Qwen3-TTS, or Chatterbox), you can point GHostPCP right at that instead. All voice cloning happens 100% locally on your own computer, and you are solely responsible for having permission to clone any audio clip you upload.

Want to take your local AI into the living room or out the front door? Open **[ PHONE ]** to spin up a 1-click encrypted Cloudflare HTTPS Quick Tunnel locked behind a 192-bit pairing token, scan the QR code with your phone, and keep chatting seamlessly with live desktop sync.

## Your Workspace, Your Rules

Flip through four built-in themes live in **[ SETTINGS ]** (Wilde Neon, Phosphor & Copper, Velvet Nocturne, and Studio Paper light mode), swap between Signature Glossy and Minimal Monochrome icons, and collapse the sidebar whenever you want more breathing room. Set your default name, voice, and preferred model once in **[ PROFILE ]** and apply it across every persona in one click, backed by 500-character prompt guardrails that keep local 8B to 14B models sharp instead of drowning them in context bloat.

Live **Web Search & URL Reading** (`WEB: OFF / ON`) stays strictly OFF by default for true air-gapped privacy. Flip it on whenever you want your AI to read a pasted link (with SSRF protection blocking local network addresses) or search via DuckDuckGo, Wikipedia, self-hosted SearXNG, Brave, or Tavily.

## See It in Action

<table>
  <tr>
    <td align="center" width="50%">
      <img src="branding/ghostpcp_ss2.png" alt="GHostPCP Studio Paper theme showing active chat and 28-volume memory recall" width="100%">
      <br><sub><strong>Studio Paper (Light Mode)</strong> · Active Chat &amp; 28-Volume Memory Recall</sub>
    </td>
    <td align="center" width="50%">
      <img src="branding/ghostpcp_ss3.png" alt="GHostPCP Velvet Nocturne theme showing local multimodal vision with mmproj" width="100%">
      <br><sub><strong>Velvet Nocturne</strong> · Local Multimodal Vision (<code>mmproj</code>)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="branding/ghostpcp_ss1.png" alt="GHostPCP Wilde Neon theme showing engine config, VRAM preflight, LoRA cartridge, and DRY anti-loop" width="100%">
      <br><sub><strong>Wilde Neon</strong> · Engine Config, VRAM Preflight, LoRA &amp; DRY Anti-Loop</sub>
    </td>
    <td align="center" width="50%">
      <img src="branding/ghostpcp_ss4.png" alt="GHostPCP Phosphor & Copper theme showing encrypted Cloudflare phone tunnel and QR pairing" width="100%">
      <br><sub><strong>Phosphor &amp; Copper</strong> · 1-Click Encrypted Phone Tunnel &amp; QR Pairing</sub>
    </td>
  </tr>
</table>

**Local Console Boot Banner (Run from Python Source / Headless API)**

<img src="branding/ghostpcp_ss5.png" alt="GHostPCP local console startup banner" width="100%">

## Quick Start

If you are on Windows and want zero setup drama, head to the [Latest Release](https://github.com/realkellyspear/GHostPCP/releases/latest), download `GHostPCP-v2.0.0-win64.zip`, unzip it anywhere, and double-click `GHostPCP.exe`. No Python, no Docker, no terminal required. Drop a `.gguf` model into `ghost_models/` (or search and pull one inside **[ CONFIG ]**), pick or create a persona, and click **MOUNT**.

Want to test the whole workflow without touching your personal files first? Import the bundled `sample_chatgpt_export.zip` into a fresh install.

If you prefer running from Python source (Python 3.11 is recommended, with 3.10 through 3.12 supported), clone the repo, install dependencies, and launch the app directly:

```bash
pip install -r requirements.txt
python ghost_pcp.py
```

## Licensing & Third-Party Notices

All first-party GHostPCP code, UI, and build scripts are licensed under **GPL-3.0-or-later**. Bundled third-party components and models keep their own licenses, including Kyutai Pocket TTS (MIT code and **CC-BY-4.0** model weights by [Kyutai](https://github.com/kyutai-labs/pocket-tts)). Check [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the complete breakdown.

## Built by Wilde Mind Press

GHostPCP is part of the local-first **GHost Suite** built by [Wilde Mind Press](https://wildemindpress.com) to pull sovereign intelligence off corporate servers:

- **GHostPCP:** GPU Hosted Pure Concentrated Personality
- **GHostTHC:** GPU Hosted Terminal Hardware Console — [github.com/realkellyspear/ghost-terminal](https://github.com/realkellyspear/ghost-terminal)
- **GHostLSD:** GPU Hosted Live SEO Discovery
- **GHostREEL:** GPU Hosted Rendering Engine for Everything Local

You can see the full suite at [ghost.wildemindpress.com](https://ghost.wildemindpress.com), follow dispatches on [Substack](https://substack.com/@wildemindpress), [Medium](https://medium.com/@realkellyspear), and [X](https://x.com/realkellyspear), or reach out at `info@wildemindpress.com` or `kellyspear@wildemindpress.com`.

If you break something, build a wild persona, or want to show off a custom LoRA cartridge you trained with the Foundry, open an issue and tell me about it. Honestly, I want to hear how it's running on your rig.
