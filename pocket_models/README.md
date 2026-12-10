# Pocket TTS ONNX Voice Assets (`pocket_models/`)

GHostPCP uses **Kyutai Pocket TTS** (`kyutai/pocket-tts`, MIT-licensed code; CC-BY-4.0 weights) via the CPU-only ONNX Runtime bundle (`KevinAHM/pocket-tts-onnx`, CC-BY-4.0).

- **`english_2026-04/`**: Base Pocket TTS ONNX graphs (`mimi_encoder.onnx`, `text_conditioner.onnx`, `flow_lm_main_int8.onnx`, `flow_lm_flow.onnx`, `mimi_decoder.onnx`, `tokenizer.model`, `bundle.json`, `bos_before_voice.npy`). Downloaded automatically on first voice bake/synthesis if not already bundled.
- **`voices/*.npy`**: Custom baked neural voice embeddings encoded from your 5–28s audio reference clips inside **[ SETTINGS ] → Read-Aloud Voice Engine**. Keep private `.npy` voice files out of public commits/releases.

> **Voice Cloning Notice:** Users are solely responsible for ensuring they have the legal right and permission to clone any voice sample they upload.
