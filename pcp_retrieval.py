# SPDX-FileCopyrightText: 2026 Kelly Spear
# SPDX-License-Identifier: GPL-3.0-or-later
"""GHostPCP — Local Semantic Vector Index for ghost_pcp_*.md Volumes.

Uses BAAI/bge-small-en-v1.5 (384-D) with dual execution support:
- Lightweight native Safetensors + Tokenizers + NumPy engine (~24ms query latency,
  0.999999+ cosine equivalence with SentenceTransformers, zero PyTorch bloat in EXE)
- Optional PyTorch / SentenceTransformers acceleration for bulk indexing when present
- Instant incremental session saving (append_session) with timestamp & recency grounding
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import math
import os
import re
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 1500
OVERLAP = 200
INDEX_VERSION = 1
SESSION_BOUNDARY = "<!-- PCP_SESSION_BOUNDARY -->"
LIVE_VOLUME_MAX_BYTES = 1_200_000


class IngestCancelledError(Exception):
    """Raised when archive ingestion or embedding is cancelled by the user."""


def _resolve_bge_model_dir(custom_dir: Optional[Path] = None) -> Path:
    """Locate BAAI/bge-small-en-v1.5 locally or download via huggingface_hub."""
    if custom_dir and Path(custom_dir).is_dir():
        if (Path(custom_dir) / "model.safetensors").is_file():
            return Path(custom_dir)

    hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots"
    if hf_cache.is_dir():
        for snap in sorted(hf_cache.iterdir()):
            if (snap / "model.safetensors").is_file() and (snap / "tokenizer.json").is_file():
                return snap

    from huggingface_hub import snapshot_download
    downloaded = snapshot_download(
        repo_id=MODEL_NAME,
        allow_patterns=["model.safetensors", "tokenizer.json", "config.json", "special_tokens_map.json", "vocab.txt"],
    )
    return Path(downloaded)


class NativeBGEModel:
    """Pure NumPy + Safetensors + Tokenizers implementation of BAAI/bge-small-en-v1.5."""

    def __init__(self, model_dir: Optional[Path] = None):
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        self.model_dir = _resolve_bge_model_dir(model_dir)
        self._st_model = None
        weights = load_file(str(self.model_dir / "model.safetensors"))
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        self.word_emb = weights["embeddings.word_embeddings.weight"]
        self.pos_emb = weights["embeddings.position_embeddings.weight"]
        self.tok_type_emb = weights["embeddings.token_type_embeddings.weight"][0]
        self.emb_ln_w = weights["embeddings.LayerNorm.weight"]
        self.emb_ln_b = weights["embeddings.LayerNorm.bias"]

        self.layers = []
        for i in range(12):
            p = f"encoder.layer.{i}."
            wqkv = np.concatenate(
                [
                    weights[p + "attention.self.query.weight"],
                    weights[p + "attention.self.key.weight"],
                    weights[p + "attention.self.value.weight"],
                ],
                axis=0,
            ).T.copy()
            bqkv = np.concatenate(
                [
                    weights[p + "attention.self.query.bias"],
                    weights[p + "attention.self.key.bias"],
                    weights[p + "attention.self.value.bias"],
                ],
                axis=0,
            )
            self.layers.append(
                (
                    wqkv,
                    bqkv,
                    weights[p + "attention.output.dense.weight"].T.copy(),
                    weights[p + "attention.output.dense.bias"],
                    weights[p + "attention.output.LayerNorm.weight"],
                    weights[p + "attention.output.LayerNorm.bias"],
                    weights[p + "intermediate.dense.weight"].T.copy(),
                    weights[p + "intermediate.dense.bias"],
                    weights[p + "output.dense.weight"].T.copy(),
                    weights[p + "output.dense.bias"],
                    weights[p + "output.LayerNorm.weight"],
                    weights[p + "output.LayerNorm.bias"],
                )
            )

    @staticmethod
    def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + np.float32(1e-12)) * w + b

    @staticmethod
    def _gelu(x: np.ndarray) -> np.ndarray:
        c0 = np.float32(0.5)
        c1 = np.float32(math.sqrt(2.0 / math.pi))
        c2 = np.float32(0.044715)
        return c0 * x * (np.float32(1.0) + np.tanh(c1 * (x + c2 * x * x * x)))

    def _forward_batch(self, texts: Sequence[str]) -> np.ndarray:
        encoded = self.tokenizer.encode_batch(list(texts))
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.float32)
        bsz, seq_len = ids.shape
        pos = np.arange(seq_len, dtype=np.int64)[None, :]
        x = self.word_emb[ids] + self.pos_emb[pos] + self.tok_type_emb
        x = self._layer_norm(x, self.emb_ln_w, self.emb_ln_b)
        attn_bias = (np.float32(1.0) - mask[:, None, None, :]) * np.float32(-10000.0)
        scale = np.float32(1.0 / math.sqrt(32.0))
        sqrt_2_pi = np.float32(math.sqrt(2.0 / math.pi))
        c_gelu = np.float32(0.044715)
        half = np.float32(0.5)
        one = np.float32(1.0)

        for wqkv, bqkv, wo, bo, ln1w, ln1b, wi, bi, wod, bod, ln2w, ln2b in self.layers:
            # Flatten batch and sequence axes so NumPy uses 2D multi-threaded SGEMM.
            qkv = (x.reshape(-1, 384) @ wqkv + bqkv).reshape(bsz, seq_len, 3, 12, 32).transpose(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            scores = np.matmul(q, k.swapaxes(-1, -2))
            scores *= scale
            scores += attn_bias
            scores -= scores.max(axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=-1, keepdims=True)
            ctx = np.matmul(scores, v).transpose(0, 2, 1, 3).reshape(-1, 384)
            x = self._layer_norm((ctx @ wo + bo).reshape(bsz, seq_len, 384) + x, ln1w, ln1b)
            inter = x.reshape(-1, 384) @ wi + bi
            gelu_arg = inter * inter * inter
            gelu_arg *= c_gelu
            gelu_arg += inter
            gelu_arg *= sqrt_2_pi
            np.tanh(gelu_arg, out=gelu_arg)
            gelu_arg += one
            inter *= half
            inter *= gelu_arg
            x = self._layer_norm((inter @ wod + bod).reshape(bsz, seq_len, 384) + x, ln2w, ln2b)

        cls = x[:, 0, :]
        norms = np.linalg.norm(cls, axis=-1, keepdims=True)
        return (cls / np.clip(norms, np.float32(1e-12), None)).astype(np.float32)

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 8,
        normalize_embeddings: bool = True,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        start_offset: int = 0,
        total_count: Optional[int] = None,
        **kwargs,
    ) -> np.ndarray:
        total = len(texts)
        overall_total = total_count if total_count is not None else (start_offset + total)
        if total == 0:
            return np.zeros((0, 384), dtype=np.float32)
        if total <= 4:
            vecs = self._forward_batch(texts)
            if progress_callback:
                try:
                    progress_callback(min(overall_total, start_offset + total), overall_total)
                except IngestCancelledError as exc:
                    exc.partial_vectors = vecs
                    raise
            return vecs

        if total >= 64 or self._st_model is not None:
            results: List[np.ndarray] = []
            try:
                if self._st_model is None:
                    from sentence_transformers import SentenceTransformer

                    self._st_model = SentenceTransformer(str(self.model_dir))
                st = self._st_model
                step = 64
                for start in range(0, total, step):
                    sub = list(texts[start : start + step])
                    vecs = st.encode(
                        sub,
                        batch_size=32,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
                    results.append(np.asarray(vecs, dtype=np.float32))
                    if progress_callback:
                        progress_callback(min(overall_total, start_offset + start + len(sub)), overall_total)
                return np.vstack(results)
            except IngestCancelledError as exc:
                if results:
                    exc.partial_vectors = np.vstack(results)
                raise
            except Exception:
                pass

        results = []
        step = max(1, min(batch_size, 8))
        try:
            for start in range(0, total, step):
                vecs = self._forward_batch(texts[start : start + step])
                results.append(vecs)
                if progress_callback:
                    progress_callback(min(overall_total, start_offset + start + len(vecs)), overall_total)
        except IngestCancelledError as exc:
            if results:
                exc.partial_vectors = np.vstack(results)
            raise
        return np.vstack(results)


def _chunk_segment(text: str) -> List[str]:
    """Chunk a single text segment into overlapping passages."""
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(start + 1, end - OVERLAP)

    header_match = re.match(r"^\s*#\s+\*\*DOCUMENT:\s*(.+?)\*\*", text)
    if header_match and chunks:
        doc_name = re.sub(r"\s+\[\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\]$", "", header_match.group(1).strip()).strip()
        lines_after = [ln.strip() for ln in text.splitlines()[1:] if ln.strip()][:2]
        title_parts = [ln for ln in lines_after if len(ln) <= 80 and not ln.startswith("#")]
        doc_label = f'{doc_name} ("{" — ".join(title_parts)}")' if title_parts else doc_name
        total = len(chunks)
        labeled: List[str] = []
        for idx, chunk in enumerate(chunks, 1):
            if total == 1:
                pos_label = "Full Document"
            elif idx == 1:
                pos_label = "Opening"
            elif idx == total:
                pos_label = "Ending"
            elif idx <= max(2, int(total * 0.25)):
                pos_label = "Early"
            elif idx >= min(total - 1, int(total * 0.75) + 1):
                pos_label = "Late"
            else:
                pos_label = "Middle"
            labeled.append(f"[Document: {doc_label} | Passage {idx} of {total} ({pos_label})]\n{chunk}")
        return labeled

    return chunks


def _compute_files_fingerprint(files: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    digest.update(f"{MODEL_NAME}:{CHUNK_SIZE}:{OVERLAP}:{INDEX_VERSION}".encode("utf-8"))
    for path in files:
        raw = path.read_bytes()
        digest.update(path.name.encode("utf-8"))
        digest.update(hashlib.sha256(raw).digest())
    return digest.hexdigest()


def load_pcp_chunks(data_dir: Path) -> Tuple[List[str], str, int]:
    """Load and chunk all ghost_pcp_*.md files in data_dir."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("ghost_pcp_*.md"))
    if not files:
        raise ValueError(f"No ghost_pcp_*.md files found in {data_dir}")

    digest = hashlib.sha256()
    digest.update(f"{MODEL_NAME}:{CHUNK_SIZE}:{OVERLAP}:{INDEX_VERSION}".encode("utf-8"))
    chunks: List[str] = []

    for path in files:
        raw = path.read_bytes()
        digest.update(path.name.encode("utf-8"))
        digest.update(hashlib.sha256(raw).digest())
        text = raw.decode("utf-8-sig", errors="replace")
        if SESSION_BOUNDARY in text:
            for segment in text.split(SESSION_BOUNDARY):
                seg = segment.strip()
                if seg:
                    chunks.extend(_chunk_segment(seg))
        else:
            chunks.extend(_chunk_segment(text))

    if not chunks:
        raise ValueError("The PCP Markdown volume files are empty.")
    return chunks, digest.hexdigest(), len(files)


def _chunks_prefix_hash(chunks: Sequence[str]) -> str:
    h = hashlib.sha256()
    for ch in chunks:
        h.update(ch.encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()


_BM25_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was",
    "were", "have", "has", "had", "not", "but", "from", "they", "their",
    "what", "when", "where", "which", "who", "why", "how", "can", "could",
    "would", "should", "will", "just", "like", "about", "into", "out", "user",
}
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_VOLUME_NAME_RE = re.compile(r"^ghost_pcp_\d+\.md$", re.IGNORECASE)


def _tokenize_bm25(text: str) -> List[str]:
    return [tok for tok in _TOKEN_RE.findall(str(text or "").lower()) if tok not in _BM25_STOPWORDS]


def _extract_message_plain_text(content: object) -> str:
    """Convert string or OpenAI multimodal content list into plain Markdown-safe text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        image_count = 0
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                ptype = str(item.get("type") or "").lower()
                if ptype == "text" and isinstance(item.get("text"), str) and item["text"].strip():
                    parts.append(item["text"].strip())
                elif ptype == "image_url":
                    image_count += 1
        if image_count:
            img_tag = "[Attached Image]" if image_count == 1 else f"[{image_count} Attached Images]"
            parts.insert(0, img_tag)
        return "\n".join(parts).strip()
    return str(content or "").strip()


_SESSION_TS_RE = re.compile(r"\[SESSION LOG:\s*(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?)?)\]")
_DOC_TS_RE = re.compile(r"#\s+\*\*DOCUMENT:[^\n]*?\[(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?)?)\]\*\*")
_TURN_TS_RE = re.compile(
    r"\*\*(?:USER|AI|User|Assistant|CONTINUITY NOTE)\s+\[(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?)?)\]:\*\*"
)
_CONV_TS_RE = re.compile(
    r"#{1,6}\s+(?:CONVERSATION|NOTE)[^\n]*\[(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?)?)\]"
)
_DOC_CHUNK_RE = re.compile(r"^\[Document:\s*(.+?)\s*\|\s*Passage\s+\d+\s+of\s+\d+\s+\([^)]+\)\]")
_NEW_UNDATED_SECTION_RE = re.compile(
    r"^\s*(?:#\s+\*\*ARCHIVE VOLUME|#{1,6}\s+(?:CONVERSATION|NOTE)|\*\*USER(?:\s+\[[^\]]+\])?:\*\*|\[Document:)"
)


def _parse_canonical_ts(raw: str) -> Optional[datetime]:
    txt = str(raw or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(txt, fmt)
        except ValueError:
            continue
    return None


def _extract_chunk_timestamp(chunk: str) -> Optional[datetime]:
    """Extract the most recent explicit conversation/session/document timestamp from a chunk."""
    text = str(chunk or "")
    for pattern in (_TURN_TS_RE, _SESSION_TS_RE, _CONV_TS_RE, _DOC_TS_RE):
        matches = pattern.findall(text)
        for cand in reversed(matches):
            parsed = _parse_canonical_ts(cand)
            if parsed is not None:
                return parsed
    return None


def _build_chunk_timestamps(chunks: Sequence[str]) -> List[Optional[datetime]]:
    """Compute per-chunk timestamps in memory, inheriting across direct split continuations."""
    out: List[Optional[datetime]] = []
    for idx, chunk in enumerate(chunks):
        dt = _extract_chunk_timestamp(chunk)
        if dt is None and idx > 0 and out[idx - 1] is not None:
            cur_doc = _DOC_CHUNK_RE.match(chunk)
            prev_doc = _DOC_CHUNK_RE.match(chunks[idx - 1])
            if cur_doc and prev_doc and cur_doc.group(1) == prev_doc.group(1):
                dt = out[idx - 1]
            elif not _NEW_UNDATED_SECTION_RE.match(chunk):
                probe = chunk.lstrip()[:40].strip()
                if len(probe) >= 24 and probe in chunks[idx - 1][-260:]:
                    dt = out[idx - 1]
        out.append(dt)
    return out


_HISTORICAL_QUERY_RE = re.compile(
    r"\b(?:database|archive|remember\s+when|one\s+time|back\s+when|ever\s+told|used\s+to|find\s+where|first\s+time|originally|birthday)\b",
    re.IGNORECASE,
)


def format_temporal_label(
    dt: Optional[datetime],
    now: Optional[datetime] = None,
    kind: str = "archive",
) -> Tuple[str, Optional[int]]:
    """Return a human-readable relative age label plus age in calendar days."""
    if dt is None:
        if kind == "document":
            return "Uploaded document — exact date not recorded", None
        return "Historical archive — exact date not recorded", None

    ref = now or datetime.now()
    delta_secs = (ref - dt).total_seconds()
    cal_days = (ref.date() - dt.date()).days
    if delta_secs < -300 or cal_days < 0:
        return f"Recorded {dt.strftime('%Y-%m-%d %H:%M')}", 0
    if cal_days == 0:
        if delta_secs < 3600:
            mins = max(1, int(delta_secs // 60))
            unit = "minute" if mins == 1 else "minutes"
            return f"{mins} {unit} ago · Today {dt.strftime('%Y-%m-%d %H:%M')}", 0
        hours = max(1, int(delta_secs // 3600))
        unit = "hour" if hours == 1 else "hours"
        return f"{hours} {unit} ago · Today {dt.strftime('%Y-%m-%d %H:%M')}", 0
    if cal_days == 1:
        return f"Yesterday · {dt.strftime('%Y-%m-%d %H:%M')}", 1
    if cal_days < 14:
        return f"{cal_days} days ago · {dt.strftime('%Y-%m-%d')}", cal_days
    if cal_days < 45:
        weeks = max(2, round(cal_days / 7))
        return f"{weeks} weeks ago · {dt.strftime('%Y-%m-%d')}", cal_days

    months = (ref.year - dt.year) * 12 + (ref.month - dt.month) - (1 if ref.day < dt.day else 0)
    if cal_days < 365:
        months = max(1, min(11, months))
        unit = "month" if months == 1 else "months"
        return f"{months} {unit} ago · {dt.strftime('%Y-%m-%d')}", cal_days

    total_months = max(12, months)
    years, rem_months = divmod(total_months, 12)
    y_unit = "year" if years == 1 else "years"
    if rem_months == 0:
        return f"{years} {y_unit} ago · {dt.strftime('%Y-%m-%d')}", cal_days
    m_unit = "month" if rem_months == 1 else "months"
    return f"{years} {y_unit}, {rem_months} {m_unit} ago · {dt.strftime('%Y-%m-%d')}", cal_days


class PCPIndex:
    """In-memory hybrid (BGE semantic + BM25 lexical) index backed by cached embeddings.npz."""

    def __init__(
        self,
        data_dir: Path,
        cache_dir: Optional[Path] = None,
        model: Optional[object] = None,
        model_dir: Optional[Path] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        cache_only: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.data_dir
        self.model_dir = model_dir
        self._model = model
        self.chunks: List[str] = []
        self._chunk_timestamps: List[Optional[datetime]] = []
        self.vectors: Optional[np.ndarray] = None
        self.file_count: int = 0
        self.fingerprint: str = ""
        self._postings: Dict[str, List[Tuple[int, int]]] = {}
        self._doc_lens: Optional[np.ndarray] = None
        self._avg_dl: float = 1.0
        self._bm25_count: int = 0
        self.reload(progress_callback=progress_callback, cache_only=cache_only)

    def _invalidate_lexical_index(self) -> None:
        self._postings = {}
        self._doc_lens = None
        self._avg_dl = 1.0
        self._bm25_count = 0

    def _ensure_lexical_index(self) -> None:
        n_docs = len(self.chunks)
        if n_docs == 0:
            self._invalidate_lexical_index()
            return
        if self._bm25_count == n_docs and self._doc_lens is not None:
            return
        postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        doc_lens = np.zeros(n_docs, dtype=np.float32)
        for idx, chunk in enumerate(self.chunks):
            toks = _tokenize_bm25(chunk)
            doc_lens[idx] = float(len(toks))
            if toks:
                for tok, tf in Counter(toks).items():
                    postings[tok].append((idx, tf))
        self._postings = dict(postings)
        self._doc_lens = doc_lens
        self._avg_dl = max(1.0, float(doc_lens.mean()))
        self._bm25_count = n_docs

    def _bm25_scores(self, query: str) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0:
            return scores
        self._ensure_lexical_index()
        assert self._doc_lens is not None
        q_toks = _tokenize_bm25(query)
        if not q_toks:
            return scores
        k1 = 1.5
        b = 0.75
        avg_dl = self._avg_dl
        for tok in set(q_toks):
            plist = self._postings.get(tok)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            if idf <= 0.0:
                continue
            for doc_idx, tf in plist:
                dl = float(self._doc_lens[doc_idx])
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                scores[doc_idx] += np.float32(idf * ((tf * (k1 + 1.0)) / max(1e-6, denom)))
        return scores

    @property
    def ready(self) -> bool:
        return bool(self.chunks) and self.vectors is not None and len(self.chunks) == self.vectors.shape[0]

    @property
    def passage_count(self) -> int:
        return len(self.chunks)

    def _get_model(self):
        if self._model is None:
            self._model = NativeBGEModel(model_dir=self.model_dir)
        return self._model

    def _save_cache(self) -> None:
        if self.vectors is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / "embeddings.npz"
        temp_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp_path,
            fingerprint=self.fingerprint,
            vectors=self.vectors,
            prefix_sha256=_chunks_prefix_hash(self.chunks),
        )
        os.replace(temp_path, cache_path)

    def reload(
        self,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        cache_only: bool = False,
    ) -> bool:
        """Load or rebuild the semantic index from ghost_pcp_*.md files."""
        prev_chunks = list(self.chunks)
        prev_vectors = self.vectors
        self.data_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(self.data_dir.glob("ghost_pcp_*.md"))
        if not files:
            self.chunks = []
            self._chunk_timestamps = []
            self.vectors = None
            self.file_count = 0
            self.fingerprint = ""
            self._invalidate_lexical_index()
            return False

        self.chunks, self.fingerprint, self.file_count = load_pcp_chunks(self.data_dir)
        self._chunk_timestamps = _build_chunk_timestamps(self.chunks)
        self._invalidate_lexical_index()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / "embeddings.npz"
        part_path = self.cache_dir / "embeddings.part.npz"
        self.vectors = None
        cached_tail_prefix: Optional[np.ndarray] = None

        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    cached_fp = str(data["fingerprint"].item())
                    vecs = data["vectors"]
                    if cached_fp == self.fingerprint and vecs.shape[0] == len(self.chunks):
                        self.vectors = vecs.astype(np.float32, copy=False)
                        if part_path.exists():
                            try:
                                part_path.unlink()
                            except OSError:
                                pass
                        if progress_callback:
                            progress_callback("Loaded cached PCP embeddings.", 1.0)
                        return True
                    if vecs.ndim == 2 and 0 < vecs.shape[0] < len(self.chunks):
                        cached_sha = str(data["prefix_sha256"].item()) if "prefix_sha256" in data else None
                        if cached_sha is None or cached_sha == _chunks_prefix_hash(self.chunks[: vecs.shape[0]]):
                            cached_tail_prefix = vecs.astype(np.float32, copy=False)
            except (OSError, ValueError, KeyError):
                pass

        if cache_only:
            self.vectors = None
            return False

        completed_parts: List[np.ndarray] = []
        done_offset = 0
        if (
            prev_vectors is not None
            and len(prev_chunks) > 0
            and prev_vectors.shape[0] == len(prev_chunks)
            and len(self.chunks) > len(prev_chunks)
            and self.chunks[: len(prev_chunks)] == prev_chunks
        ):
            completed_parts = [prev_vectors.astype(np.float32, copy=False)]
            done_offset = len(prev_chunks)
        elif cached_tail_prefix is not None:
            completed_parts = [cached_tail_prefix]
            done_offset = int(cached_tail_prefix.shape[0])

        if part_path.exists():
            try:
                with np.load(part_path, allow_pickle=False) as part_data:
                    part_fp = str(part_data["fingerprint"].item())
                    part_vecs = part_data["vectors"]
                    if (
                        part_fp == self.fingerprint
                        and part_vecs.ndim == 2
                        and done_offset < part_vecs.shape[0] < len(self.chunks)
                    ):
                        completed_parts = [part_vecs.astype(np.float32, copy=False)]
                        done_offset = int(part_vecs.shape[0])
            except (OSError, ValueError, KeyError):
                pass

        total_chunks = len(self.chunks)
        if progress_callback:
            if done_offset > 0:
                progress_callback(
                    f"Resuming indexing at {done_offset:,} / {total_chunks:,} passages...",
                    0.52 + 0.46 * (done_offset / total_chunks),
                )
            else:
                progress_callback(
                    f"Indexing {self.file_count} PCP volumes ({total_chunks:,} passages)...",
                    0.52,
                )

        model = self._get_model()
        slice_size = 256
        cursor = done_offset

        def _save_partial() -> None:
            if not completed_parts:
                return
            merged = np.vstack(completed_parts).astype(np.float32, copy=False)
            temp_part = part_path.with_suffix(".tmp.npz")
            np.savez(temp_part, fingerprint=self.fingerprint, vectors=merged)
            os.replace(temp_part, part_path)

        try:
            while cursor < total_chunks:
                batch_end = min(total_chunks, cursor + slice_size)
                sub_chunks = self.chunks[cursor:batch_end]
                base_done = cursor
                slice_len = len(sub_chunks)
                pending_end_progress: Optional[Tuple[str, float]] = None

                def _on_batch(done: int, total: int, _base: int = base_done, _slen: int = slice_len):
                    nonlocal pending_end_progress
                    if progress_callback and total_chunks > 0:
                        overall = min(total_chunks, _base + done)
                        frac = 0.52 + 0.46 * (overall / total_chunks)
                        msg = f"Embedding passages: {overall:,} / {total_chunks:,} ({int(overall * 100 / total_chunks)}%)..."
                        if done >= _slen:
                            # Defer slice-boundary progress until the slice vectors are appended & checkpointed.
                            pending_end_progress = (msg, frac)
                        else:
                            progress_callback(msg, frac)

                if hasattr(model, "encode"):
                    try:
                        vecs = model.encode(
                            sub_chunks,
                            batch_size=16,
                            normalize_embeddings=True,
                            progress_callback=_on_batch,
                        )
                    except TypeError:
                        vecs = model.encode(
                            sub_chunks,
                            batch_size=32,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                            convert_to_numpy=True,
                        )
                        _on_batch(slice_len, slice_len)
                else:
                    raise RuntimeError("Invalid embedding model object.")

                completed_parts.append(np.asarray(vecs, dtype=np.float32))
                cursor = batch_end
                if cursor < total_chunks:
                    _save_partial()
                    if pending_end_progress and progress_callback:
                        progress_callback(*pending_end_progress)
        except IngestCancelledError as exc:
            partial = getattr(exc, "partial_vectors", None)
            if partial is not None and len(partial) > 0:
                completed_parts.append(np.asarray(partial, dtype=np.float32))
            _save_partial()
            raise

        self.vectors = np.vstack(completed_parts).astype(np.float32, copy=False)
        self._save_cache()
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        if progress_callback:
            progress_callback(
                f"Indexed {self.file_count} volumes ({total_chunks:,} passages).",
                1.0,
            )
        return True

    def _append_text_block(self, block_text: str, ts: str) -> dict:
        """Append a pre-formatted Markdown block into ghost_pcp_*.md and index it incrementally."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not _chunk_segment(block_text):
            raise ValueError("Text produced no indexable passages.")

        files = sorted(self.data_dir.glob("ghost_pcp_*.md"))
        target_file: Optional[Path] = None
        if files:
            last_file = files[-1]
            raw_last = last_file.read_bytes().decode("utf-8-sig", errors="replace")
            if SESSION_BOUNDARY in raw_last and last_file.stat().st_size < LIVE_VOLUME_MAX_BYTES:
                target_file = last_file
            else:
                nums = [int(n) for f in files for n in re.findall(r"\d+", f.stem)]
                next_num = (max(nums) + 1) if nums else (len(files) + 1)
                target_file = self.data_dir / f"ghost_pcp_{next_num:02d}.md"
        else:
            target_file = self.data_dir / "ghost_pcp_01.md"

        if target_file.exists():
            existing = target_file.read_bytes().decode("utf-8-sig", errors="replace").rstrip()
            updated_text = f"{existing}\n\n{SESSION_BOUNDARY}\n\n{block_text}\n"
        else:
            updated_text = f"{SESSION_BOUNDARY}\n\n{block_text}\n"
        target_file.write_text(updated_text, encoding="utf-8", newline="\n")

        # Chunk directly from the written disk bytes so Windows/POSIX line endings stay exact with load_pcp_chunks().
        written_seg = (
            target_file.read_bytes()
            .decode("utf-8-sig", errors="replace")
            .split(SESSION_BOUNDARY)[-1]
            .strip()
        )
        new_chunks = _chunk_segment(written_seg)

        model = self._get_model()
        new_vecs = np.asarray(
            model.encode(new_chunks, batch_size=8, normalize_embeddings=True),
            dtype=np.float32,
        )

        if self.vectors is None or not self.chunks:
            self.chunks = list(new_chunks)
            self.vectors = new_vecs
        else:
            self.chunks.extend(new_chunks)
            self.vectors = np.vstack([self.vectors, new_vecs]).astype(np.float32, copy=False)

        self._chunk_timestamps = _build_chunk_timestamps(self.chunks)
        all_files = sorted(self.data_dir.glob("ghost_pcp_*.md"))
        self.file_count = len(all_files)
        self.fingerprint = _compute_files_fingerprint(all_files)
        self._invalidate_lexical_index()
        self._save_cache()

        return {
            "saved_to": target_file.name,
            "timestamp": ts,
            "passages_added": len(new_chunks),
            "total_volumes": self.file_count,
            "total_passages": len(self.chunks),
        }

    def append_session(
        self,
        messages: Sequence[dict],
        timestamp_str: Optional[str] = None,
        continuity_note: Optional[str] = None,
    ) -> dict:
        """Save a live conversation thread into ghost_pcp_*.md with a timestamp and index it immediately."""
        ts = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [f"## **[SESSION LOG: {ts}]**", ""]
        turn_count = 0
        for m in messages:
            role = str(m.get("role") or "").lower().strip()
            content = _extract_message_plain_text(m.get("content"))
            content = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", content, flags=re.IGNORECASE).strip()
            if not content or role not in ("user", "assistant"):
                continue
            speaker = "USER" if role == "user" else "AI"
            lines.append(f"**{speaker} [{ts}]:** {content}")
            lines.append("")
            turn_count += 1

        if turn_count == 0:
            raise ValueError("No conversation messages to save.")
        if continuity_note and str(continuity_note).strip():
            lines.append(f"**CONTINUITY NOTE [{ts}]:** {str(continuity_note).strip()}")
            lines.append("")

        result = self._append_text_block("\n".join(lines).strip(), ts)
        result["turns_saved"] = turn_count
        return result

    def append_document(self, filename: str, text: str, timestamp_str: Optional[str] = None) -> dict:
        """Append an extracted document (.pdf/.txt/.md) into ghost_pcp_*.md and index it immediately."""
        clean = str(text or "").strip()
        if not clean:
            raise ValueError("Document contains no readable text to save.")
        ts = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        safe_name = Path(filename).name
        files = sorted(self.data_dir.glob("ghost_pcp_*.md"))
        if files:
            raw_last = files[-1].read_text(encoding="utf-8-sig", errors="replace")
            header_prefix = f"# **DOCUMENT: {safe_name}"
            if header_prefix in raw_last and (
                clean in raw_last
                or (len(clean) >= 400 and clean[:400] in raw_last and clean[-400:] in raw_last)
            ):
                return {
                    "saved_to": files[-1].name,
                    "timestamp": ts,
                    "passages_added": 0,
                    "total_volumes": self.file_count,
                    "total_passages": len(self.chunks),
                    "filename": safe_name,
                }
        doc_block = f"# **DOCUMENT: {safe_name} [{ts}]**\n\n{clean}"
        result = self._append_text_block(doc_block, ts)
        result["filename"] = safe_name
        return result

    def search_detailed(
        self,
        query: str,
        limit: int = 4,
        now: Optional[datetime] = None,
        extra_queries: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, object]]:
        """Return top-k matching archive passages using hybrid BGE + BM25 + temporal grounding."""
        if not self.ready or self.vectors is None:
            return []
        ref = now or datetime.now()
        model = self._get_model()

        candidate_queries: List[str] = []
        seen_q: set = set()
        for cand in [query, *(extra_queries or ())]:
            clean_q = str(cand or "").strip()
            if clean_q and clean_q not in seen_q:
                seen_q.add(clean_q)
                candidate_queries.append(clean_q)
        if not candidate_queries:
            return []

        prompted_list = ["Represent this sentence for searching relevant passages: " + q for q in candidate_queries]
        q_vecs = np.asarray(model.encode(prompted_list, normalize_embeddings=True), dtype=np.float32)
        if q_vecs.ndim == 1:
            q_vecs = q_vecs.reshape(1, -1)

        scores: Optional[np.ndarray] = None
        best_sem: Optional[np.ndarray] = None
        best_bm25_norm: Optional[np.ndarray] = None
        for idx_q, q_text in enumerate(candidate_queries):
            sem_q = (self.vectors @ q_vecs[idx_q]).astype(np.float32, copy=False)
            bm25_q = self._bm25_scores(q_text)
            bm25_norm_q = bm25_q / (bm25_q + np.float32(2.5))
            blended_q = sem_q + np.float32(0.18) * bm25_norm_q
            if scores is None:
                scores = blended_q.copy()
                best_sem = sem_q.copy()
                best_bm25_norm = bm25_norm_q.copy()
            else:
                improve_mask = blended_q > scores
                scores = np.where(improve_mask, blended_q, scores)
                best_sem = np.where(improve_mask, sem_q, best_sem)
                best_bm25_norm = np.where(improve_mask, bm25_norm_q, best_bm25_norm)

        assert scores is not None and best_sem is not None and best_bm25_norm is not None
        raw_scores = best_sem
        bm25_norm = best_bm25_norm
        historical_lookup = any(bool(_HISTORICAL_QUERY_RE.search(q_text)) for q_text in candidate_queries)

        n_total = len(self.chunks)
        if len(self._chunk_timestamps) != n_total:
            self._chunk_timestamps = _build_chunk_timestamps(self.chunks)
        chunk_ts = self._chunk_timestamps
        any_dated = any(t is not None for t in chunk_ts)

        if not any_dated:
            # Exported undated volumes place newest conversations first (index 0) and oldest last;
            # apply a gentle chronological prior when no inline timestamps exist.
            scores += np.linspace(0.02, 0.0, n_total, dtype=np.float32)

        if not historical_lookup:
            tail_window = min(n_total, 2000)
            tail_start = n_total - tail_window
            for idx in range(n_total):
                chunk = self.chunks[idx]
                dt = chunk_ts[idx]
                if dt is not None and raw_scores[idx] >= 0.62:
                    age_days = max(0, (ref.date() - dt.date()).days)
                    if age_days <= 1:
                        scores[idx] += np.float32(0.035)
                    elif age_days <= 14:
                        scores[idx] += np.float32(0.025)
                    elif age_days <= 45:
                        scores[idx] += np.float32(0.015)
                    elif age_days <= 180:
                        scores[idx] += np.float32(0.008)

                if idx >= tail_start:
                    if ("[Document:" in chunk or "# **DOCUMENT:" in chunk) and raw_scores[idx] >= 0.62:
                        scores[idx] += np.float32(0.035)
                    elif dt is None and "[SESSION LOG:" in chunk and raw_scores[idx] >= 0.64:
                        recency_rank = (idx - tail_start + 1) / max(1, tail_window)
                        scores[idx] += np.float32(0.025 * max(0.25, recency_rank))

        k = max(1, int(limit))
        best_indices = [int(i) for i in np.argsort(-scores)[:k]]
        out: List[Dict[str, object]] = []
        for i in best_indices:
            text = self.chunks[i]
            kind = "document" if ("[Document:" in text or "# **DOCUMENT:" in text) else (
                "session" if "[SESSION LOG:" in text else "archive"
            )
            dt = chunk_ts[i]
            temporal_label, age_days = format_temporal_label(dt, now=ref, kind=kind)
            out.append({
                "index": i,
                "score": round(float(scores[i]), 4),
                "semantic": round(float(raw_scores[i]), 4),
                "lexical": round(float(bm25_norm[i]), 4),
                "kind": kind,
                "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S") if dt is not None else None,
                "temporal_label": temporal_label,
                "age_days": age_days,
                "text": text,
            })
        return out

    def search_formatted(
        self,
        query: str,
        limit: int = 4,
        now: Optional[datetime] = None,
        extra_queries: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Return top-k matching archive excerpts prefixed with deterministic temporal context tags."""
        try:
            items = self.search_detailed(query, limit=limit, now=now, extra_queries=extra_queries)
        except TypeError:
            items = self.search_detailed(query, limit=limit, now=now)
        return [
            f"[Memory timing: {item['temporal_label']}]\n{item['text']}"
            for item in items
        ]

    def search(self, query: str, limit: int = 4) -> List[str]:
        """Return top-k matching archive excerpts, prioritizing newer timestamped sessions."""
        return [str(item["text"]) for item in self.search_detailed(query, limit=limit)]

    def _safe_volume_path(self, filename: str) -> Path:
        safe = Path(str(filename or "")).name
        if not _VOLUME_NAME_RE.match(safe):
            raise ValueError(f"Invalid volume filename '{filename}'. Expected ghost_pcp_NN.md.")
        return self.data_dir / safe

    def list_volumes(self) -> List[Dict[str, object]]:
        if not self.data_dir.is_dir():
            return []
        out: List[Dict[str, object]] = []
        for path in sorted(self.data_dir.glob("ghost_pcp_*.md")):
            try:
                st = path.stat()
                out.append({
                    "filename": path.name,
                    "bytes": int(st.st_size),
                    "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                })
            except OSError:
                continue
        return out

    def read_volume(self, filename: str) -> str:
        path = self._safe_volume_path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"Volume '{path.name}' not found.")
        return path.read_text(encoding="utf-8-sig", errors="replace")

    def save_volume(
        self,
        filename: str,
        content: str,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> dict:
        path = self._safe_volume_path(filename)
        clean = str(content or "").strip()
        if not clean:
            raise ValueError("Volume content cannot be empty (use delete if you want to remove a volume).")
        if path.is_file():
            backup_dir = self.data_dir / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(path, backup_dir / f"{path.stem}_{stamp}.md")
        path.write_text(clean + "\n", encoding="utf-8", newline="\n")
        self.reload(progress_callback=progress_callback)
        return {
            "filename": path.name,
            "total_volumes": self.file_count,
            "total_passages": self.passage_count,
        }

    def delete_volume(
        self,
        filename: str,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> dict:
        path = self._safe_volume_path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"Volume '{path.name}' not found.")
        backup_dir = self.data_dir / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy2(path, backup_dir / f"{path.stem}_deleted_{stamp}.md")
        path.unlink()
        self.reload(progress_callback=progress_callback)
        return {
            "deleted": path.name,
            "total_volumes": self.file_count,
            "total_passages": self.passage_count,
        }
