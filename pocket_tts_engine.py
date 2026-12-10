# SPDX-FileCopyrightText: 2026 Kelly Spear
# SPDX-License-Identifier: GPL-3.0-or-later
"""Built-in Pocket TTS ONNX engine and 1-click custom .wav -> .npy voice cloning (0 GB GPU VRAM).

Core ONNX graph runner adapted from KevinAHM/pocket-tts-onnx (CC-BY-4.0),
based on Kyutai Pocket TTS (kyutai/pocket-tts).
"""
from __future__ import annotations

import io
import json
import os
import queue
import re
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort
import scipy.signal
import sentencepiece as spm
import soundfile as sf

POCKET_BUNDLE_NAME = "english_2026-04"
POCKET_BASE_URL = (
    f"https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/{POCKET_BUNDLE_NAME}"
)
POCKET_CORE_FILES = (
    "bundle.json",
    "bos_before_voice.npy",
    "tokenizer.model",
    "text_conditioner.onnx",
    "mimi_encoder.onnx",
    "flow_lm_main_int8.onnx",
    "flow_lm_flow.onnx",
    "mimi_decoder.onnx",
)
DEFAULT_FP32_STEMS: Tuple[str, ...] = ("mimi_decoder", "flow_lm_flow")

MAX_REF_SECONDS = 28.0
MIN_REF_SECONDS = 1.5
_SENTINEL = object()

_POCKET_LOCK = threading.Lock()
_POCKET_ENGINE: Any = None
_POCKET_ENGINE_KEY: Optional[Tuple[Path, str, Tuple[str, ...]]] = None
_VOICE_EMBED_CACHE: Dict[str, Tuple[float, np.ndarray]] = {}
_VOICE_STATE_CACHE: Dict[str, Tuple[float, Dict[str, np.ndarray]]] = {}


def _slugify_voice_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "").strip()).strip("_").lower()
    if not clean:
        raise ValueError("Enter a short name for the custom voice (e.g. max).")
    return clean[:48]


def _download_with_part(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "GHostPCP/1.5"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(part, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 512)
            if not chunk:
                break
            out_f.write(chunk)
    os.replace(part, dest)


def ensure_pocket_assets(
    pocket_dir: Path,
    auto_download: bool = True,
    extra_files: Tuple[str, ...] = (),
) -> Path:
    """Ensure the Pocket TTS ONNX English bundle and voices directory exist."""
    pdir = Path(pocket_dir)
    bundle_dir = pdir / POCKET_BUNDLE_NAME
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (pdir / "voices").mkdir(parents=True, exist_ok=True)

    needed = list(POCKET_CORE_FILES) + [f for f in extra_files if f not in POCKET_CORE_FILES]
    for fname in needed:
        target = bundle_dir / fname
        if target.is_file() and target.stat().st_size > 0:
            continue
        if not auto_download:
            raise FileNotFoundError(f"Missing Pocket TTS ONNX asset: {target}")
        _download_with_part(f"{POCKET_BASE_URL}/{fname}", target)
    return bundle_dir


def _load_audio_mono_24k(path: Path, target_sr: int = 24000, max_seconds: Optional[float] = None) -> np.ndarray:
    """Load an audio file into float32 mono normalized safely at target_sr."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1)
    if arr.size == 0:
        raise ValueError("Audio sample is empty.")

    dur_sec = float(arr.size) / float(sr or target_sr)
    if dur_sec < MIN_REF_SECONDS:
        raise ValueError(f"Voice sample is {dur_sec:.1f}s, need at least {MIN_REF_SECONDS:.1f}s of clear speech.")

    if max_seconds is not None and max_seconds > 0:
        max_samples = int(max_seconds * int(sr))
        if arr.size > max_samples:
            arr = arr[:max_samples]

    if int(sr) != int(target_sr):
        gcd = int(np.gcd(int(sr), int(target_sr)))
        up = int(target_sr) // gcd
        down = int(sr) // gcd
        arr = scipy.signal.resample_poly(arr, up, down).astype(np.float32)

    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.99:
        arr = (arr * (0.98 / peak)).astype(np.float32)
    return arr.reshape(1, 1, -1)


class PocketTTSOnnx:
    """CPU-only ONNX inference engine for Kyutai Pocket TTS zero-shot voice cloning."""

    TOKENS_PER_SECOND_ESTIMATE = 3.0
    GEN_SECONDS_PADDING = 2.0

    def __init__(
        self,
        bundle_dir: Path,
        precision: str = "int8",
        fp32_stems: Tuple[str, ...] = DEFAULT_FP32_STEMS,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.precision = precision if precision in ("int8", "fp32") else "int8"
        self.fp32_stems = tuple(fp32_stems)
        self.providers = ["CPUExecutionProvider"]

        meta_path = self.bundle_dir / "bundle.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing Pocket TTS bundle metadata: {meta_path}")
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        self.sample_rate = int(self.metadata["sample_rate"])
        self.frame_rate = float(self.metadata["frame_rate"])
        self.samples_per_frame = int(self.metadata["samples_per_frame"])
        self.frame_duration = self.samples_per_frame / self.sample_rate
        self.latent_dim = int(self.metadata["latent_dim"])
        self.conditioning_dim = int(self.metadata["conditioning_dim"])
        self.pad_with_spaces_for_short_inputs = bool(
            self.metadata.get("pad_with_spaces_for_short_inputs", False)
        )
        self.remove_semicolons = bool(self.metadata.get("remove_semicolons", False))
        self.model_recommended_frames_after_eos = self.metadata.get(
            "model_recommended_frames_after_eos"
        )
        self.max_token_per_chunk = int(self.metadata.get("max_token_per_chunk", 50))
        self.insert_bos_before_voice = bool(self.metadata.get("insert_bos_before_voice", False))

        tokenizer_file = self.bundle_dir / self.metadata["tokenizer_file"]
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.Load(str(tokenizer_file))

        self.bos_before_voice = None
        bos_file = self.metadata.get("bos_before_voice_file")
        if bos_file:
            self.bos_before_voice = np.load(self.bundle_dir / bos_file, allow_pickle=False).astype(np.float32)

        self.flow_state_manifest = self.metadata["flow_lm_state_manifest"]
        self.mimi_state_manifest = self.metadata["mimi_state_manifest"]
        self._load_models()

    def _make_session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(os.cpu_count() or 4, 4)
        opts.inter_op_num_threads = 1
        return opts

    def _model_file(self, stem: str) -> Path:
        if self.precision == "int8" and stem not in self.fp32_stems:
            quantized = self.bundle_dir / f"{stem}_int8.onnx"
            if quantized.is_file():
                return quantized
        fp32 = self.bundle_dir / f"{stem}.onnx"
        if fp32.is_file():
            return fp32
        quantized_fallback = self.bundle_dir / f"{stem}_int8.onnx"
        if quantized_fallback.is_file():
            return quantized_fallback
        raise FileNotFoundError(f"Missing ONNX model for {stem} in {self.bundle_dir}")

    def _load_models(self) -> None:
        opts = self._make_session_options()
        self.mimi_encoder = ort.InferenceSession(
            str(self.bundle_dir / "mimi_encoder.onnx"), sess_options=opts, providers=self.providers
        )
        self.text_conditioner = ort.InferenceSession(
            str(self.bundle_dir / "text_conditioner.onnx"), sess_options=opts, providers=self.providers
        )
        self.flow_lm_main = ort.InferenceSession(
            str(self._model_file("flow_lm_main")), sess_options=opts, providers=self.providers
        )
        self.flow_lm_flow = ort.InferenceSession(
            str(self._model_file("flow_lm_flow")), sess_options=opts, providers=self.providers
        )
        self.mimi_decoder = ort.InferenceSession(
            str(self._model_file("mimi_decoder")), sess_options=opts, providers=self.providers
        )

    @staticmethod
    def _numpy_dtype(dtype: str):
        return {
            "float32": np.float32,
            "float16": np.float16,
            "int64": np.int64,
            "bool": np.bool_,
        }[dtype]

    @staticmethod
    def _make_filled_array(shape: List[int], dtype, fill: str) -> np.ndarray:
        if fill == "nan":
            return np.full(shape, np.nan, dtype=dtype)
        if fill == "ones":
            return np.ones(shape, dtype=dtype)
        return np.zeros(shape, dtype=dtype)

    def _init_state(self, manifest: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        state: Dict[str, np.ndarray] = {}
        for entry in manifest:
            dtype = self._numpy_dtype(entry["dtype"])
            state[entry["input_name"]] = self._make_filled_array(
                entry["shape"], dtype=dtype, fill=entry["fill"]
            )
        return state

    @staticmethod
    def _clone_state(state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {key: value.copy() for key, value in state.items()}

    @staticmethod
    def _update_state_from_outputs(
        state: Dict[str, np.ndarray],
        result: List[np.ndarray],
        manifest: List[Dict[str, Any]],
        output_offset: int,
    ) -> None:
        for entry in manifest:
            state[entry["input_name"]] = result[output_offset + entry["index"]]

    def encode_voice_file(self, audio_path: Path, max_seconds: float = MAX_REF_SECONDS) -> np.ndarray:
        audio = _load_audio_mono_24k(audio_path, target_sr=self.sample_rate, max_seconds=max_seconds)
        embeddings = self.mimi_encoder.run(None, {"audio": audio})[0]
        while embeddings.ndim > 3:
            embeddings = embeddings.squeeze(0)
        if embeddings.ndim < 3:
            embeddings = embeddings[None]
        return np.asarray(embeddings, dtype=np.float32)

    def _prepare_voice_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float32)
        while arr.ndim > 3:
            arr = arr.squeeze(0)
        if arr.ndim < 3:
            arr = arr.reshape(1, -1, arr.shape[-1])
        if self.insert_bos_before_voice and self.bos_before_voice is not None:
            arr = np.concatenate([self.bos_before_voice, arr], axis=1)
        return arr

    def condition_voice_embeddings(self, embeddings: np.ndarray) -> Dict[str, np.ndarray]:
        voice_embeddings = self._prepare_voice_embeddings(embeddings)
        state = self._init_state(self.flow_state_manifest)
        empty_seq = np.zeros((1, 0, self.latent_dim), dtype=np.float32)
        result = self.flow_lm_main.run(
            None,
            {"sequence": empty_seq, "text_embeddings": voice_embeddings, **state},
        )
        self._update_state_from_outputs(state, result, self.flow_state_manifest, output_offset=2)
        return state

    def _prepare_text_prompt(self, text: str) -> Tuple[str, int]:
        cleaned = str(text or "").strip()
        if not cleaned:
            raise ValueError("No speakable text in message.")
        cleaned = cleaned.replace("\n", " ").replace("\r", " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if self.remove_semicolons:
            cleaned = cleaned.replace(";", ",")

        word_count = len(cleaned.split())
        frames_after_eos_guess = 3 if word_count <= 4 else 1
        if not cleaned[0].isupper():
            cleaned = cleaned[0].upper() + cleaned[1:]
        if cleaned[-1].isalnum():
            cleaned = cleaned + "."
        if self.pad_with_spaces_for_short_inputs and word_count < 5:
            cleaned = (" " * 8) + cleaned
        return cleaned, frames_after_eos_guess

    def _tokenize(self, text: str) -> np.ndarray:
        prepared, _ = self._prepare_text_prompt(text)
        token_ids = self.tokenizer.Encode(prepared)
        return np.array(token_ids, dtype=np.int64).reshape(1, -1)

    @staticmethod
    def _find_boundary_indices(tokens: List[int], boundary_tokens: set) -> List[int]:
        indices = [0]
        previous_was_boundary = False
        for index, token in enumerate(tokens):
            if token in boundary_tokens:
                previous_was_boundary = True
            else:
                if previous_was_boundary:
                    indices.append(index)
                previous_was_boundary = False
        indices.append(len(tokens))
        return indices

    def _segments_from_boundaries(
        self, tokens: List[int], boundary_indices: List[int]
    ) -> List[Tuple[int, str]]:
        segments: List[Tuple[int, str]] = []
        for i in range(len(boundary_indices) - 1):
            start = boundary_indices[i]
            end = boundary_indices[i + 1]
            decoded = self.tokenizer.Decode(tokens[start:end])
            segments.append((end - start, decoded))
        return segments

    def _split_into_best_sentences(self, text: str) -> List[str]:
        prepared, _ = self._prepare_text_prompt(text)
        prepared = prepared.strip()
        tokens = self.tokenizer.Encode(prepared)

        eos_tokens = set(self.tokenizer.Encode(".!...?")[1:])
        boundaries = self._find_boundary_indices(tokens, eos_tokens)
        segments = self._segments_from_boundaries(tokens, boundaries)

        fallback_tokens = set(self.tokenizer.Encode(",;:")[1:])
        refined: List[Tuple[int, str]] = []
        for count, seg_text in segments:
            if count <= self.max_token_per_chunk:
                refined.append((count, seg_text))
                continue
            sub_tokens = self.tokenizer.Encode(seg_text.strip())
            sub_boundaries = self._find_boundary_indices(sub_tokens, fallback_tokens)
            sub_segments = self._segments_from_boundaries(sub_tokens, sub_boundaries)
            if len(sub_segments) > 1:
                refined.extend(sub_segments)
            else:
                refined.append((count, seg_text))

        chunks: List[str] = []
        current_chunk = ""
        current_count = 0
        for count, seg_text in refined:
            if not current_chunk:
                current_chunk = seg_text
                current_count = count
                continue
            if current_count + count > self.max_token_per_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = seg_text
                current_count = count
            else:
                current_chunk += " " + seg_text
                current_count += count
        if current_chunk:
            chunks.append(current_chunk.strip())
        return chunks

    def _estimate_max_gen_len(self, token_count: int) -> int:
        gen_len_sec = token_count / self.TOKENS_PER_SECOND_ESTIMATE + self.GEN_SECONDS_PADDING
        return int(np.ceil(gen_len_sec * self.frame_rate))

    @staticmethod
    def _build_flow_buffers(lsd_steps: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        steps = max(1, int(lsd_steps))
        dt = 1.0 / steps
        buffers: List[Tuple[np.ndarray, np.ndarray]] = []
        for j in range(steps):
            s = j / steps
            t = s + dt
            buffers.append(
                (np.array([[s]], dtype=np.float32), np.array([[t]], dtype=np.float32))
            )
        return buffers

    def _run_flow_lm_chunk(
        self,
        initial_state: Dict[str, np.ndarray],
        text_ids: np.ndarray,
        frames_after_eos: int,
        temperature: float,
        lsd_steps: int,
        max_frames: Optional[int] = None,
    ):
        state = self._clone_state(initial_state)
        text_embeddings = self.text_conditioner.run(None, {"token_ids": text_ids})[0]
        if text_embeddings.ndim == 2:
            text_embeddings = text_embeddings[None]

        empty_seq = np.zeros((1, 0, self.latent_dim), dtype=np.float32)
        empty_text = np.zeros((1, 0, self.conditioning_dim), dtype=np.float32)

        result = self.flow_lm_main.run(
            None,
            {"sequence": empty_seq, "text_embeddings": text_embeddings, **state},
        )
        self._update_state_from_outputs(state, result, self.flow_state_manifest, output_offset=2)

        curr = np.full((1, 1, self.latent_dim), np.nan, dtype=np.float32)
        eos_step = None
        frame_limit = max_frames or self._estimate_max_gen_len(int(text_ids.shape[1]))
        steps = max(1, int(lsd_steps))
        dt = 1.0 / steps
        st_buffers = self._build_flow_buffers(steps)

        for step in range(frame_limit):
            result = self.flow_lm_main.run(
                None,
                {"sequence": curr, "text_embeddings": empty_text, **state},
            )
            conditioning = result[0]
            eos_logit = result[1]
            self._update_state_from_outputs(state, result, self.flow_state_manifest, output_offset=2)

            if eos_logit[0][0] > -4.0 and eos_step is None:
                eos_step = step
            if eos_step is not None and step >= eos_step + frames_after_eos:
                break

            if temperature > 0:
                std = float(np.sqrt(temperature))
                x = np.random.normal(0.0, std, (1, self.latent_dim)).astype(np.float32)
            else:
                x = np.zeros((1, self.latent_dim), dtype=np.float32)

            for s_arr, t_arr in st_buffers:
                flow = self.flow_lm_flow.run(
                    None,
                    {"c": conditioning, "s": s_arr, "t": t_arr, "x": x},
                )[0]
                x = x + flow * dt

            latent = x.reshape(1, 1, self.latent_dim)
            yield latent
            curr = latent

    def _decode_worker(
        self,
        latent_queue: queue.Queue,
        audio_chunks: List[np.ndarray],
        errors: List[BaseException],
        decode_chunk_size: int = 12,
    ) -> None:
        try:
            mimi_state = self._init_state(self.mimi_state_manifest)
            buffered: List[np.ndarray] = []
            decoded = 0
            while True:
                item = latent_queue.get()
                if item is _SENTINEL:
                    break
                buffered.append(item)  # type: ignore[arg-type]
                if len(buffered) - decoded >= decode_chunk_size:
                    chunk = np.concatenate(buffered[decoded : decoded + decode_chunk_size], axis=1)
                    result = self.mimi_decoder.run(None, {"latent": chunk, **mimi_state})
                    audio_chunks.append(result[0].reshape(-1))
                    self._update_state_from_outputs(
                        mimi_state, result, self.mimi_state_manifest, output_offset=1
                    )
                    decoded += decode_chunk_size

            if decoded < len(buffered):
                chunk = np.concatenate(buffered[decoded:], axis=1)
                result = self.mimi_decoder.run(None, {"latent": chunk, **mimi_state})
                audio_chunks.append(result[0].reshape(-1))
        except BaseException as exc:
            errors.append(exc)

    def generate_from_state(
        self,
        text: str,
        base_state: Dict[str, np.ndarray],
        temperature: float = 0.65,
        lsd_steps: int = 3,
    ) -> np.ndarray:
        full_audio: List[np.ndarray] = []
        for chunk in self._split_into_best_sentences(text):
            _, guess = self._prepare_text_prompt(chunk)
            effective_frames = self.model_recommended_frames_after_eos or (guess + 2)
            text_ids = self._tokenize(chunk)

            latent_queue: queue.Queue = queue.Queue()
            audio_chunks: List[np.ndarray] = []
            errors: List[BaseException] = []
            decoder = threading.Thread(
                target=self._decode_worker,
                args=(latent_queue, audio_chunks, errors),
                daemon=True,
            )
            decoder.start()

            for latent in self._run_flow_lm_chunk(
                base_state,
                text_ids,
                frames_after_eos=effective_frames,
                temperature=temperature,
                lsd_steps=lsd_steps,
            ):
                latent_queue.put(latent)
            latent_queue.put(_SENTINEL)
            decoder.join()

            if errors:
                raise errors[0]
            if audio_chunks:
                full_audio.append(np.concatenate(audio_chunks))

        if not full_audio:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(full_audio)


def scan_pocket_voices(pocket_dir: Path) -> List[Dict[str, str]]:
    """Return all baked .npy custom voice clones in pocket_models/voices/."""
    voices_dir = Path(pocket_dir) / "voices"
    out: List[Dict[str, str]] = []
    seen = set()
    if voices_dir.is_dir():
        for fpath in sorted(voices_dir.glob("*.npy")):
            vid = fpath.stem
            if not vid or vid in seen:
                continue
            seen.add(vid)
            pretty = vid.replace("_", " ").replace("-", " ").title()
            out.append({
                "id": vid,
                "label": f"{pretty} (Custom Cloned .npy)",
                "custom": "true",
            })
    if not out:
        out.append({
            "id": "default",
            "label": "No baked voice yet (Bake .wav clone below)",
            "custom": "false",
        })
    return out


def get_pocket_engine(
    pocket_dir: Path,
    precision: str = "int8",
    fp32_stems: Tuple[str, ...] = DEFAULT_FP32_STEMS,
) -> PocketTTSOnnx:
    """Return a cached CPU-only PocketTTSOnnx engine singleton."""
    global _POCKET_ENGINE, _POCKET_ENGINE_KEY
    pdir = Path(pocket_dir).resolve()
    fp32_key = tuple(sorted(fp32_stems))
    key = (pdir, precision, fp32_key)
    with _POCKET_LOCK:
        if _POCKET_ENGINE is not None and _POCKET_ENGINE_KEY == key:
            return _POCKET_ENGINE

        extra_files = tuple(f"{stem}.onnx" for stem in fp32_key)
        bundle_dir = ensure_pocket_assets(pdir, auto_download=True, extra_files=extra_files)
        engine = PocketTTSOnnx(bundle_dir, precision=precision, fp32_stems=fp32_key)
        _POCKET_ENGINE = engine
        _POCKET_ENGINE_KEY = key
        _VOICE_STATE_CACHE.clear()
        return engine


def _resolve_voice_npy(voice_name: str, pocket_dir: Path) -> Path:
    voices_dir = Path(pocket_dir) / "voices"
    requested = str(voice_name or "").strip()
    candidates: List[Path] = []
    if requested:
        candidates.append(voices_dir / f"{requested}.npy")
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", requested).strip("_").lower()
        if slug and slug != requested:
            candidates.append(voices_dir / f"{slug}.npy")

    for cand in candidates:
        if cand.is_file():
            return cand

    if voices_dir.is_dir():
        baked = sorted(voices_dir.glob("*.npy"))
        if baked:
            return baked[0]

    raise FileNotFoundError(
        "No baked Pocket voice found yet. Open Settings -> Built-in Pocket TTS ONNX and bake a clean audio sample first."
    )


def _get_cached_voice_state(
    voice_name: str,
    pocket_dir: Path,
    engine: PocketTTSOnnx,
) -> Dict[str, np.ndarray]:
    npy_path = _resolve_voice_npy(voice_name, pocket_dir)
    mtime = npy_path.stat().st_mtime
    cache_key = str(npy_path.resolve())

    cached_state = _VOICE_STATE_CACHE.get(cache_key)
    if cached_state is not None and cached_state[0] == mtime:
        return cached_state[1]

    cached_emb = _VOICE_EMBED_CACHE.get(cache_key)
    if cached_emb is None or cached_emb[0] != mtime:
        emb = np.asarray(np.load(npy_path, allow_pickle=False), dtype=np.float32)
        _VOICE_EMBED_CACHE[cache_key] = (mtime, emb)
    else:
        emb = cached_emb[1]

    state = engine.condition_voice_embeddings(emb)
    _VOICE_STATE_CACHE[cache_key] = (mtime, state)
    return state


def synthesize_pocket_wav(
    text: str,
    voice_name: str,
    pocket_dir: Path,
    temperature: float = 0.65,
    lsd_steps: int = 3,
    precision: str = "int8",
    fp32_stems: Tuple[str, ...] = DEFAULT_FP32_STEMS,
) -> bytes:
    """Synthesize clean 24 kHz WAV bytes on CPU from a baked Pocket TTS voice clone."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        raise ValueError("No speakable text in message.")

    engine = get_pocket_engine(pocket_dir, precision=precision, fp32_stems=fp32_stems)
    with _POCKET_LOCK:
        base_state = _get_cached_voice_state(voice_name, pocket_dir, engine)
        samples = engine.generate_from_state(
            cleaned,
            base_state=base_state,
            temperature=temperature,
            lsd_steps=lsd_steps,
        )

    if samples.size == 0:
        raise RuntimeError("Pocket TTS did not produce audio output.")

    buf = io.BytesIO()
    sf.write(buf, samples, engine.sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def bake_pocket_voice(
    audio_source: Union[Path, bytes],
    voice_name: str,
    pocket_dir: Path,
    filename_hint: str = "sample.wav",
    max_seconds: float = MAX_REF_SECONDS,
) -> Dict[str, Any]:
    """Encode an audio sample with Mimi ONNX into a reusable pocket_models/voices/<name>.npy file."""
    t0 = time.perf_counter()
    slug = _slugify_voice_name(voice_name)
    voices_dir = Path(pocket_dir) / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    out_path = voices_dir / f"{slug}.npy"

    engine = get_pocket_engine(pocket_dir)
    temp_file: Optional[Path] = None
    try:
        if isinstance(audio_source, (bytes, bytearray)):
            ext = Path(filename_hint or "sample.wav").suffix.lower() or ".wav"
            with tempfile.NamedTemporaryFile(prefix="ghost_pocket_", suffix=ext, delete=False) as tf:
                tf.write(audio_source)
                temp_file = Path(tf.name)
            src_path = temp_file
        else:
            src_path = Path(audio_source)
            if not src_path.is_file():
                raise FileNotFoundError(f"Audio sample not found: {src_path}")

        with _POCKET_LOCK:
            embeddings = engine.encode_voice_file(src_path, max_seconds=max_seconds)
            # Pre-warm the KV cache state right now so the first spoken reply is instant
            warmed_state = engine.condition_voice_embeddings(embeddings)

        tmp_npy = out_path.with_suffix(".tmp.npy")
        np.save(tmp_npy, embeddings)
        os.replace(tmp_npy, out_path)

        resolved = str(out_path.resolve())
        mtime = out_path.stat().st_mtime
        _VOICE_EMBED_CACHE[resolved] = (mtime, embeddings)
        _VOICE_STATE_CACHE[resolved] = (mtime, warmed_state)
    finally:
        if temp_file is not None:
            try:
                temp_file.unlink(missing_ok=True)
            except OSError:
                pass

    elapsed = round(time.perf_counter() - t0, 2)
    pretty = slug.replace("_", " ").replace("-", " ").title()
    return {
        "voice_id": slug,
        "label": f"{pretty} (Custom Cloned .npy)",
        "path": str(out_path),
        "shape": list(embeddings.shape),
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
        "elapsed_sec": elapsed,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GHoStPCP Pocket TTS ONNX voice helper")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_bake = sub.add_parser("bake", help="Bake an audio sample into pocket_models/voices/<name>.npy")
    p_bake.add_argument("audio_path")
    p_bake.add_argument("voice_name")
    p_bake.add_argument("--dir", default=str(Path(__file__).resolve().parent / "pocket_models"))

    p_speak = sub.add_parser("speak", help="Synthesize a WAV using a baked Pocket voice")
    p_speak.add_argument("voice_name")
    p_speak.add_argument("text")
    p_speak.add_argument("out_wav")
    p_speak.add_argument("--dir", default=str(Path(__file__).resolve().parent / "pocket_models"))
    p_speak.add_argument("--steps", type=int, default=3)
    p_speak.add_argument("--temp", type=float, default=0.65)

    args = parser.parse_args()
    if args.cmd == "bake":
        res = bake_pocket_voice(Path(args.audio_path), args.voice_name, Path(args.dir))
        print(f"Baked custom Pocket voice '{res['voice_id']}' -> {res['path']} ({res['shape']}, {res['size_kb']} KB in {res['elapsed_sec']}s)")
    elif args.cmd == "speak":
        wav_data = synthesize_pocket_wav(
            args.text,
            voice_name=args.voice_name,
            pocket_dir=Path(args.dir),
            temperature=args.temp,
            lsd_steps=args.steps,
        )
        Path(args.out_wav).write_bytes(wav_data)
        print(f"Synthesized {len(wav_data)} bytes -> {args.out_wav}")
