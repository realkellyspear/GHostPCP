# SPDX-FileCopyrightText: 2026 Kelly Spear
# SPDX-License-Identifier: GPL-3.0-or-later
# Note: DPO candidate filtering and scoring logic is adapted from Get GHoSTeD (MIT).
"""GHostPCP — GHoSTeD Persona Foundry (ShareGPT Slicer, Author Style Mode & DPO Seeds)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


TURN_PATTERN = re.compile(
    r"\*\*(USER|AI)(?:\s+\[([^\]]+)\])?:\*\*\s*(.*?)(?=\n\n\*\*(?:USER|AI)(?:\s+\[[^\]]+\])?:\*\*|\Z)",
    re.DOTALL,
)
DOCUMENT_HEADER_RE = re.compile(
    r"(?m)^#\s+\*\*DOCUMENT:\s*(.+?)\*\*\s*$",
)
ARCHIVE_VOLUME_HEADER_RE = re.compile(
    r"(?m)^#\s+\*\*(?:ARCHIVE\s+VOLUME\s+\d+|Full Conversation History)\*\*\s*$",
)
PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:page\s*)?\d{1,5}(?:\s*/\s*\d{1,5})?\s*$",
    re.IGNORECASE,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\"'\u201d])\s+(?=[A-Z0-9\"\u201c])")
BOILERPLATE_PARA_RE = re.compile(
    r"^(?:"
    r"copyright\s+(?:\u00a9|\(c\))?\s*\d{4}|"
    r"all rights reserved\.?|"
    r"isbn(?:-1[03])?\s*[:#]?\s*[\d-]+|"
    r"table of contents|"
    r"printed in (?:the )?(?:united states|u\.s\.a\.|uk|canada)"
    r")\b",
    re.IGNORECASE,
)

AUTHOR_STYLE_PROMPTS: Tuple[str, ...] = (
    "Continue this passage in the same voice and pacing:\n\n{context}",
    "Keep writing from where this leaves off, matching the tone:\n\n{context}",
    "Pick up the narrative right after this excerpt:\n\n{context}",
    "Write the next section in this exact style:\n\n{context}",
    "Carry this forward naturally without shifting voice:\n\n{context}",
    "Here is an excerpt—draft what comes immediately next:\n\n{context}",
    "Extend this piece while keeping the same cadence and word choice:\n\n{context}",
    "Follow this passage directly with the next few paragraphs:\n\n{context}",
)

AUTHOR_TITLE_PROMPTS: Tuple[str, ...] = (
    "Continue this excerpt from \"{title}\" in the same voice:\n\n{context}",
    "Write what comes next in \"{title}\", matching this rhythm and tone:\n\n{context}",
    "Pick up \"{title}\" right where this passage ends:\n\n{context}",
    "Carry \"{title}\" forward seamlessly from this section:\n\n{context}",
)

# ---------------------------------------------------------------------
# DPO Candidate Bouncer (ported from Get GHoSTeD dpo_builder.py)
# ---------------------------------------------------------------------

ATTACHMENT_RE = re.compile(
    r"!\[[^\]]*\]\([^)]+\)"
    r"|\[(?:attached\s*:[^\]]*|attachment[^\]]*|image|file|audio|video)\]"
    r"|\b[\w-]+\.(?:pdf|png|jpe?g|webp|gif|docx?|xlsx?|csv)\b"
    r"|\b(?:point your camera|in this (?:image|photo|picture|screenshot)|your handwriting|profile pic(?:ture)?)\b",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
STANDALONE_ACTION_RE = re.compile(
    r"(?m)^[ \t]*(?<!\*)\*(?![\s*])[^*\n]+(?<![\s*])\*(?!\*)[ \t]*$"
)
INLINE_ACTION_RE = re.compile(r"(?<!\*)\*(?![\s*])[^*\n]+(?<![\s*])\*(?!\*)")
TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):", re.IGNORECASE)
TRUNCATED_END_RE = re.compile(r"(?:[,;:\\(\[{\-\u2013\u2014\u2026]|\.\.\.)$")
ASSISTANT_BOILERPLATE_RE = re.compile(
    r"\b(?:"
    r"as an ai(?:\s+(?:language\s+)?model)?|"
    r"as a large language model|"
    r"i(?:'m| am) sorry you(?:'re| are) feeling|"
    r"let me know if there(?:'s| is) anything(?:\s+specific)?\s+i can help|"
    r"how can i assist you|"
    r"i(?:'d| would) be happy to help|"
    r"here(?:'s| is) my plan to tackle|"
    r"ready (?:for|to try) (?:the next|another) one|"
    r"i cannot fulfill this request|"
    r"i (?:don't|do not) have personal (?:feelings|experiences|opinions)"
    r")\b",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[a-z0-9']+")
SYNTAX_GARBAGE = set("{}[]|\\/<>=+^~#@$%&`")


def _normalize_entry(entry: object) -> tuple[str, str, str, bool]:
    if isinstance(entry, dict):
        prompt = str(entry.get("prompt", "") or "")
        chosen = str(entry.get("chosen", "") or "")
        timestamp = str(entry.get("timestamp", "") or "")
        has_attachment = bool(entry.get("has_attachment"))
        return prompt, chosen, timestamp, has_attachment
    if isinstance(entry, tuple):
        prompt = str(entry[0]) if len(entry) > 0 else ""
        chosen = str(entry[1]) if len(entry) > 1 else ""
        timestamp = str(entry[2]) if len(entry) > 2 else ""
        return prompt, chosen, timestamp, False
    raise TypeError(f"Unsupported turn entry type: {type(entry).__name__}")


def _parse_timestamp(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def has_attachment_signal(
    prompt: str,
    chosen: str,
    has_attachment: bool = False,
) -> bool:
    """Return True if a turn references or contains an uploaded attachment."""
    if has_attachment:
        return True
    combined = f"{prompt} {chosen}"
    return bool(ATTACHMENT_RE.search(combined))


def sanitize_text(text: str, strip_roleplay: bool = False) -> str:
    """Strip URLs and roleplay action markers while preserving paragraph breaks."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = URL_RE.sub("", cleaned)
    cleaned = STANDALONE_ACTION_RE.sub("", cleaned)
    if strip_roleplay:
        cleaned = INLINE_ACTION_RE.sub("", cleaned)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def passes_gate_1_syntax(text: str, max_symbol_ratio: float = 0.15) -> bool:
    """Reject code blocks, Python tracebacks, and syntax-heavy replies."""
    if "```" in text or TRACEBACK_RE.search(text):
        return False
    letter_count = sum(1 for ch in text if ch.isalpha())
    if letter_count == 0:
        return False
    garbage_count = sum(1 for ch in text if ch in SYNTAX_GARBAGE)
    return (garbage_count / letter_count) <= max_symbol_ratio


def passes_gate_2_structure(
    text: str,
    min_words: int = 10,
    max_words: int = 300,
) -> bool:
    """Ensure the reply falls in the target word band and is not obviously truncated."""
    if not text or TRUNCATED_END_RE.search(text):
        return False
    word_count = len(text.split())
    return min_words <= word_count <= max_words


def passes_gate_prompt(
    text: str,
    min_words: int = 4,
    min_chars: int = 20,
    max_words: int = 400,
) -> bool:
    """Ensure the user prompt is self-contained and within the target word band."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False
    word_count = len(stripped.split())
    return min_words <= word_count <= max_words


def passes_gate_boilerplate(text: str) -> bool:
    """Reject generic corporate or tutoring assistant boilerplate."""
    return not bool(ASSISTANT_BOILERPLATE_RE.search(text))


def _entropy_stats(text: str) -> tuple[float, int]:
    tokens = WORD_RE.findall(text.lower())
    total = len(tokens)
    if total == 0:
        return 0.0, 0
    counts = Counter(tokens)
    unique = len(counts)
    if unique <= 1:
        return 0.0, unique
    entropy = -sum((count / total) * math.log2(count / total) for count in counts.values())
    return entropy, unique


def shannon_entropy(text: str) -> float:
    """Return unnormalized Shannon word entropy in bits."""
    entropy, _ = _entropy_stats(text)
    return entropy


def normalized_shannon_entropy(text: str) -> float:
    """Return Shannon word entropy normalized by log2(unique_words) in [0.0, 1.0]."""
    entropy, unique = _entropy_stats(text)
    if unique <= 1:
        return 0.0
    return entropy / math.log2(unique)


def score_dpo_candidate(text: str) -> float:
    """Score a candidate by lexical information multiplied by repetition discipline."""
    entropy, unique = _entropy_stats(text)
    if unique <= 1:
        return 0.0
    return entropy * (entropy / math.log2(unique))


def run_dpo_bouncer(
    turns: Iterable[object],
    max_pairs: int = 400,
    min_words: int = 10,
    max_words: int = 300,
    max_symbol_ratio: float = 0.15,
    jaccard_limit: float = 0.60,
    blast_before: int = 1,
    blast_after: int = 2,
    blast_window_seconds: int = 3600,
    strip_roleplay: bool = False,
    min_prompt_words: int = 4,
    min_prompt_chars: int = 20,
    max_prompt_words: int = 400,
) -> list[dict[str, str]]:
    """Filter, score, deduplicate, and cap conversation turns into DPO candidate rows."""
    if max_pairs <= 0:
        return []

    normalized = [_normalize_entry(entry) for entry in turns]
    timestamps = [_parse_timestamp(timestamp) for _, _, timestamp, _ in normalized]
    total_turns = len(normalized)

    quarantined: set[int] = set()
    for idx, (prompt, chosen, _, has_attachment) in enumerate(normalized):
        if not has_attachment_signal(prompt, chosen, has_attachment):
            continue
        start = max(0, idx - blast_before)
        end = min(total_turns, idx + blast_after + 1)
        anchor_ts = timestamps[idx]
        for neighbor_idx in range(start, end):
            neighbor_ts = timestamps[neighbor_idx]
            if (
                anchor_ts is None
                or neighbor_ts is None
                or abs((neighbor_ts - anchor_ts).total_seconds()) <= blast_window_seconds
            ):
                quarantined.add(neighbor_idx)

    scored_survivors: list[tuple[float, int, set[str], str, str]] = []
    for idx, (raw_prompt, raw_chosen, _, _) in enumerate(normalized):
        if idx in quarantined:
            continue

        prompt = sanitize_text(raw_prompt, strip_roleplay=strip_roleplay)
        chosen = sanitize_text(raw_chosen, strip_roleplay=strip_roleplay)
        if not prompt or not chosen:
            continue

        if not passes_gate_prompt(
            prompt,
            min_words=min_prompt_words,
            min_chars=min_prompt_chars,
            max_words=max_prompt_words,
        ):
            continue
        if not passes_gate_boilerplate(chosen):
            continue
        if not passes_gate_1_syntax(chosen, max_symbol_ratio=max_symbol_ratio):
            continue
        if not passes_gate_2_structure(chosen, min_words=min_words, max_words=max_words):
            continue

        word_set = set(WORD_RE.findall(chosen.lower()))
        if not word_set:
            continue

        score = score_dpo_candidate(chosen)
        scored_survivors.append((score, len(word_set), word_set, prompt, chosen))

    scored_survivors.sort(key=lambda item: (item[0], item[1]), reverse=True)

    accepted: list[dict[str, str]] = []
    accepted_word_sets: list[set[str]] = []

    for _, _, word_set, prompt, chosen in scored_survivors:
        is_duplicate = False
        for prev_set in accepted_word_sets:
            overlap = len(word_set & prev_set) / len(word_set | prev_set)
            if overlap >= jaccard_limit:
                is_duplicate = True
                break
        if is_duplicate:
            continue

        accepted_word_sets.append(word_set)
        accepted.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": "",
        })
        if len(accepted) >= max_pairs:
            break

    return accepted


def select_dpo_candidates(
    all_entries: list[tuple[str, ...]],
    recent_entries: list[tuple[str, ...]],
    max_pairs: int = 400,
    fallback_threshold: int = 100,
    **kwargs: object,
) -> list[dict[str, str]]:
    """Select DPO seeds from the recent slice, falling back to 100% on tiny exports."""
    candidates = run_dpo_bouncer(recent_entries, max_pairs=max_pairs, **kwargs)
    if len(candidates) < fallback_threshold and len(all_entries) > len(recent_entries):
        return run_dpo_bouncer(all_entries, max_pairs=max_pairs, **kwargs)
    return candidates


# ---------------------------------------------------------------------
# Volume Readers (ghost_pcp_*.md)
# ---------------------------------------------------------------------

def _volume_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"ghost_pcp_(\d+)", path.stem, re.IGNORECASE)
    return (int(match.group(1)) if match else 0, path.name.lower())


def list_pcp_volume_files(persona_dir: Path) -> list[Path]:
    """Return numerically sorted ghost_pcp_*.md files in persona_dir."""
    root = Path(persona_dir)
    if not root.is_dir():
        return []
    return sorted(root.glob("ghost_pcp_*.md"), key=_volume_sort_key)


def extract_pairs_from_pcp_volumes(persona_dir: Path) -> list[tuple[str, str, str]]:
    """Extract (user, assistant, timestamp) interaction pairs from ghost_pcp_*.md."""
    turns: list[tuple[str, str, str]] = []
    for path in list_pcp_volume_files(persona_dir):
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        for role, timestamp, content in TURN_PATTERN.findall(text):
            cleaned = content.replace("<!-- PCP_SESSION_BOUNDARY -->", "").strip()
            if cleaned:
                turns.append((
                    "user" if role == "USER" else "assistant",
                    cleaned,
                    str(timestamp or "").strip(),
                ))

    pairs: list[tuple[str, str, str]] = []
    user_turns: list[str] = []
    assistant_turns: list[str] = []
    turn_timestamp = ""

    def flush() -> None:
        nonlocal turn_timestamp
        if user_turns and assistant_turns:
            pairs.append((
                "\n".join(user_turns).strip(),
                "\n".join(assistant_turns).strip(),
                turn_timestamp,
            ))
        user_turns.clear()
        assistant_turns.clear()
        turn_timestamp = ""

    for role, content, timestamp in turns:
        if role == "user":
            if assistant_turns:
                flush()
            user_turns.append(content)
            if timestamp and not turn_timestamp:
                turn_timestamp = timestamp
        elif user_turns:
            assistant_turns.append(content)
            if timestamp and not turn_timestamp:
                turn_timestamp = timestamp
    flush()
    return pairs


def _clean_doc_title(raw_title: str) -> str:
    title = re.sub(r"\s*\[\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\]\s*$", "", raw_title.strip())
    return Path(title).stem.replace("_", " ").strip()


def extract_documents_from_pcp_volumes(persona_dir: Path) -> list[tuple[str, str]]:
    """Extract (title, text) documents from # **DOCUMENT: ...** blocks or raw prose volumes."""
    documents: list[tuple[str, str]] = []
    for path in list_pcp_volume_files(persona_dir):
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        text = text.replace("<!-- PCP_SESSION_BOUNDARY -->", "")
        matches = list(DOCUMENT_HEADER_RE.finditer(text))
        if matches:
            for idx, match in enumerate(matches):
                start = match.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                body = text[start:end]
                body = TURN_PATTERN.sub("", body).strip()
                if body:
                    documents.append((_clean_doc_title(match.group(1)), body))
        elif not TURN_PATTERN.search(text):
            stripped = ARCHIVE_VOLUME_HEADER_RE.sub("", text).strip()
            if stripped:
                documents.append((_clean_doc_title(path.stem), stripped))
    return documents


# ---------------------------------------------------------------------
# Dataset Builders (Chat Slicer & Author Style Mode)
# ---------------------------------------------------------------------

def build_chat_training_datasets(
    pairs: list[tuple[str, str, str]],
    recent_percent: float = 40.0,
    system_prompt: Optional[str] = None,
) -> tuple[list[dict], list[dict[str, str]], dict]:
    """Build ShareGPT training records and DPO candidate seeds from chat pairs."""
    if not 0 < recent_percent <= 100:
        raise ValueError("recent_percent must be greater than 0 and at most 100.")
    if not pairs:
        raise ValueError("No complete user/assistant interactions were found in this persona's volumes.")

    keep_count = max(1, math.floor(len(pairs) * (recent_percent / 100.0) + 0.5))
    recent_pairs = pairs[-keep_count:]

    records: list[dict] = []
    clean_sys = str(system_prompt or "").strip()
    for user, assistant, _ in recent_pairs:
        conversations: list[dict[str, str]] = []
        if clean_sys:
            conversations.append({"from": "system", "value": clean_sys})
        conversations.extend((
            {"from": "human", "value": user},
            {"from": "gpt", "value": assistant},
        ))
        records.append({"conversations": conversations})

    dpo_candidates = select_dpo_candidates(pairs, recent_pairs)
    stats = {
        "mode": "chat",
        "total_pairs": len(pairs),
        "training_count": len(records),
        "dpo_count": len(dpo_candidates),
        "recent_percent": float(recent_percent),
    }
    return records, dpo_candidates, stats


def _clean_author_prose(raw_text: str) -> list[str]:
    """Normalize raw document text into clean non-boilerplate prose paragraphs."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    kept_lines: list[str] = []
    for line in normalized.split("\n"):
        if PAGE_NUMBER_LINE_RE.match(line):
            continue
        kept_lines.append(line.rstrip())
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    paragraphs: list[str] = []
    for para in re.split(r"\n\s*\n", collapsed):
        clean_para = re.sub(r"[ \t]+", " ", para).strip()
        if not clean_para:
            continue
        if len(clean_para.split()) < 4 and BOILERPLATE_PARA_RE.search(clean_para):
            continue
        if len(clean_para) < 200 and BOILERPLATE_PARA_RE.search(clean_para):
            continue
        paragraphs.append(clean_para)
    return paragraphs


def _split_long_paragraph(para: str, target_words: int = 200, max_words: int = 280) -> list[str]:
    """Split oversized single paragraphs on sentence boundaries without altering prose."""
    words = para.split()
    if len(words) <= max_words:
        return [para]
    sentences = SENTENCE_SPLIT_RE.split(para)
    if len(sentences) <= 1:
        # Hard fallback split on word boundaries if document lacks sentence punctuation
        return [
            " ".join(words[idx:idx + target_words])
            for idx in range(0, len(words), target_words)
            if words[idx:idx + target_words]
        ]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        s_words = len(sentence.split())
        if current and current_words + s_words > max_words:
            chunks.append(" ".join(current).strip())
            current = [sentence]
            current_words = s_words
        else:
            current.append(sentence)
            current_words += s_words
    if current:
        chunks.append(" ".join(current).strip())
    return chunks


def _segment_author_blocks(
    raw_text: str,
    min_words: int = 100,
    target_words: int = 200,
    max_words: int = 320,
) -> list[str]:
    """Group cleaned paragraphs into balanced ~120-320 word passage blocks."""
    paragraphs: list[str] = []
    for para in _clean_author_prose(raw_text):
        paragraphs.extend(_split_long_paragraph(para, target_words=target_words, max_words=max_words))

    blocks: list[str] = []
    current: list[str] = []
    current_words = 0
    for para in paragraphs:
        p_words = len(para.split())
        if current and current_words >= min_words and current_words + p_words > max_words:
            blocks.append("\n\n".join(current).strip())
            current = [para]
            current_words = p_words
        else:
            current.append(para)
            current_words += p_words
            if current_words >= target_words:
                blocks.append("\n\n".join(current).strip())
                current = []
                current_words = 0

    if current:
        if blocks and current_words < 50:
            merged_words = len(blocks[-1].split()) + current_words
            if merged_words <= max_words + 60:
                blocks[-1] = (blocks[-1] + "\n\n" + "\n\n".join(current)).strip()
            elif current_words >= 20:
                blocks.append("\n\n".join(current).strip())
        elif current_words >= 20:
            blocks.append("\n\n".join(current).strip())
    return [b for b in blocks if len(b.split()) >= 20]


def _is_usable_doc_title(title: str) -> bool:
    clean = title.strip()
    if not clean or len(clean) > 80:
        return False
    if re.fullmatch(r"ghost[\s_-]*pcp[\s_-]*\d+", clean, re.IGNORECASE):
        return False
    return bool(re.search(r"[a-zA-Z]{2,}", clean))


def build_author_style_datasets(
    documents: list[tuple[str, str]],
    recent_percent: float = 100.0,
    system_prompt: Optional[str] = None,
) -> tuple[list[dict], list[dict[str, str]], dict]:
    """Build style-continuation ShareGPT records (100% verbatim author prose on gpt turns)."""
    if not 0 < recent_percent <= 100:
        raise ValueError("recent_percent must be greater than 0 and at most 100.")
    if not documents:
        raise ValueError("No documents or prose volumes were found for Author Style Mode.")

    raw_pairs: list[tuple[str, str, str]] = []
    usable_docs = 0
    for title, text in documents:
        blocks = _segment_author_blocks(text)
        if len(blocks) < 2:
            continue
        usable_docs += 1
        for idx in range(len(blocks) - 1):
            raw_pairs.append((title, blocks[idx], blocks[idx + 1]))

    if not raw_pairs:
        raise ValueError(
            "Documents were too short to form continuation pairs (need at least ~80 words of prose per document)."
        )

    keep_count = max(1, math.floor(len(raw_pairs) * (recent_percent / 100.0) + 0.5))
    selected = raw_pairs[-keep_count:]

    records: list[dict] = []
    dpo_inputs: list[tuple[str, str, str]] = []
    clean_sys = str(system_prompt or "").strip()
    prompt_idx = 0
    title_idx = 0

    for idx, (title, context_block, target_block) in enumerate(selected):
        if idx % 3 == 2 and _is_usable_doc_title(title):
            template = AUTHOR_TITLE_PROMPTS[title_idx % len(AUTHOR_TITLE_PROMPTS)]
            prompt = template.format(title=title, context=context_block)
            title_idx += 1
        else:
            template = AUTHOR_STYLE_PROMPTS[prompt_idx % len(AUTHOR_STYLE_PROMPTS)]
            prompt = template.format(context=context_block)
            prompt_idx += 1

        conversations: list[dict[str, str]] = []
        if clean_sys:
            conversations.append({"from": "system", "value": clean_sys})
        conversations.extend((
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": target_block},
        ))
        records.append({"conversations": conversations})
        dpo_inputs.append((prompt, target_block, ""))

    dpo_candidates = run_dpo_bouncer(
        dpo_inputs,
        max_pairs=400,
        min_words=15,
        max_words=400,
        max_prompt_words=500,
    )
    stats = {
        "mode": "author",
        "documents_processed": usable_docs,
        "total_pairs": len(raw_pairs),
        "training_count": len(records),
        "dpo_count": len(dpo_candidates),
        "recent_percent": float(recent_percent),
    }
    return records, dpo_candidates, stats


# ---------------------------------------------------------------------
# Per-Persona Staging Helpers (pcp_data/personas/<id>/ghosted/)
# ---------------------------------------------------------------------

def ghosted_stage_dir(persona_dir: Path) -> Path:
    """Return the GHoSTeD dataset staging directory inside a persona folder."""
    return Path(persona_dir) / "ghosted"


def _truncate_preview(text: str, limit: int = 180) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit - 1].rstrip() + "…"


def _extract_sample_preview(records: Sequence[dict]) -> list[dict[str, str]]:
    if not records:
        return []
    indices = [0] if len(records) == 1 else [0, len(records) - 1]
    previews: list[dict[str, str]] = []
    for idx in indices:
        convo = records[idx].get("conversations") or []
        human_val = next((c.get("value", "") for c in convo if c.get("from") == "human"), "")
        gpt_val = next((c.get("value", "") for c in convo if c.get("from") == "gpt"), "")
        previews.append({
            "index": idx + 1,
            "human": _truncate_preview(human_val),
            "gpt": _truncate_preview(gpt_val),
        })
    return previews


def write_ghosted_stage(
    persona_dir: Path,
    records: list[dict],
    dpo_candidates: list[dict[str, str]],
    mode: str,
    recent_percent: float,
    source_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write training_data.jsonl, dpo_candidates.jsonl, and manifest.json to persona_dir/ghosted/."""
    stage_dir = ghosted_stage_dir(persona_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    training_path = stage_dir / "training_data.jsonl"
    dpo_path = stage_dir / "dpo_candidates.jsonl"
    manifest_path = stage_dir / "manifest.json"

    training_content = "\n".join(json.dumps(row, ensure_ascii=False) for row in records)
    if training_content:
        training_content += "\n"
    dpo_content = "\n".join(json.dumps(row, ensure_ascii=False) for row in dpo_candidates)
    if dpo_content:
        dpo_content += "\n"

    training_path.write_text(training_content, encoding="utf-8")
    dpo_path.write_text(dpo_content, encoding="utf-8")

    now_iso = datetime.now().isoformat(timespec="seconds")
    sample_preview = _extract_sample_preview(records)
    manifest = {
        "mode": mode,
        "recent_percent": float(recent_percent),
        "training_count": len(records),
        "dpo_count": len(dpo_candidates),
        "updated_at": now_iso,
        "source_summary": dict(source_summary or {}),
        "sample_preview": sample_preview,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "staged": True,
        "stage_dir": str(stage_dir),
        "training_file": str(training_path),
        "dpo_file": str(dpo_path),
        "manifest_file": str(manifest_path),
        "training_count": len(records),
        "dpo_count": len(dpo_candidates),
        "mode": mode,
        "recent_percent": float(recent_percent),
        "updated_at": now_iso,
        "source_summary": dict(source_summary or {}),
        "sample_preview": sample_preview,
    }


def read_ghosted_stage_status(persona_dir: Path) -> Dict[str, Any]:
    """Read staged GHoSTeD dataset metadata from persona_dir/ghosted/ without crashing."""
    stage_dir = ghosted_stage_dir(persona_dir)
    training_path = stage_dir / "training_data.jsonl"
    dpo_path = stage_dir / "dpo_candidates.jsonl"
    manifest_path = stage_dir / "manifest.json"

    staged = training_path.is_file()
    manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
        except Exception:
            manifest = {}

    training_count = int(manifest.get("training_count") or 0)
    if staged and training_count == 0:
        try:
            training_count = sum(
                1 for ln in training_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            )
        except OSError:
            training_count = 0

    dpo_count = int(manifest.get("dpo_count") or 0)
    if dpo_path.is_file() and dpo_count == 0:
        try:
            dpo_count = sum(
                1 for ln in dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            )
        except OSError:
            dpo_count = 0

    return {
        "staged": staged,
        "stage_dir": str(stage_dir),
        "training_file": str(training_path) if staged else "",
        "dpo_file": str(dpo_path) if dpo_path.is_file() else "",
        "manifest_file": str(manifest_path) if manifest_path.is_file() else "",
        "training_count": training_count,
        "dpo_count": dpo_count,
        "mode": str(manifest.get("mode") or ""),
        "recent_percent": manifest.get("recent_percent"),
        "updated_at": str(manifest.get("updated_at") or ""),
        "source_summary": manifest.get("source_summary") if isinstance(manifest.get("source_summary"), dict) else {},
        "sample_preview": manifest.get("sample_preview") if isinstance(manifest.get("sample_preview"), list) else [],
    }
