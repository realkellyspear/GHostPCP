# SPDX-FileCopyrightText: 2026 Kelly Spear
# SPDX-License-Identifier: GPL-3.0-or-later
"""Automated unit tests for GHostPCP ingestion, corporate filter, retrieval, and API."""
from __future__ import annotations

import io
import json
import re
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcp_ingest import extract_pairs_from_data, filter_pairs, ingest_files, write_pcp_volumes
from pcp_retrieval import IngestCancelledError, PCPIndex, SESSION_BOUNDARY, load_pcp_chunks


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True, **kwargs):
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.zeros(384, dtype=np.float32)
            v[0] = 1.0 if "motel" in tl else 0.1
            v[1] = 1.0 if "mars" in tl else 0.1
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


class GHostPCPTests(unittest.TestCase):
    def test_generation_lease_is_atomic_and_abort_is_stream_aware(self):
        import ghost_pcp

        original_llm = ghost_pcp.STATE.llm
        ghost_pcp.STATE.llm = object()
        self.addCleanup(setattr, ghost_pcp.STATE, "llm", original_llm)
        self.addCleanup(ghost_pcp.STATE.end_generation)
        ghost_pcp.STATE.end_generation()
        generation_id = ghost_pcp.STATE.begin_generation(streaming=True)
        self.assertTrue(ghost_pcp.STATE.busy)
        self.assertTrue(ghost_pcp.STATE.streaming)
        self.assertTrue(ghost_pcp.STATE.request_abort())
        self.assertTrue(ghost_pcp.STATE.abort_requested)
        with self.assertRaises(ghost_pcp.HTTPException):
            ghost_pcp.STATE.begin_generation(streaming=False)
        ghost_pcp.STATE.end_generation(generation_id)
        self.assertFalse(ghost_pcp.STATE.busy)
        self.assertFalse(ghost_pcp.STATE.abort_requested)

    def test_stream_abort_preserves_partial_response_and_releases_generation(self):
        import ghost_pcp

        class FakeLLM:
            def create_chat_completion(self, **kwargs):
                return iter([
                    {"choices": [{"delta": {"content": "visible "}}]},
                    {"choices": [{"delta": {"content": "discarded"}}]},
                ])

        original_llm = ghost_pcp.STATE.llm
        ghost_pcp.STATE.llm = FakeLLM()
        self.addCleanup(setattr, ghost_pcp.STATE, "llm", original_llm)
        self.addCleanup(ghost_pcp.STATE.end_generation)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ):
            request = ghost_pcp.ChatRequest(
                model="test-model",
                messages=[{"role": "user", "content": "test"}],
                stream=True,
            )
            generation_id = ghost_pcp.STATE.begin_generation(streaming=True)
            stream = ghost_pcp._stream_generator(
                request,
                [{"role": "user", "content": "test"}],
                generation_id,
                show_reasoning=False,
            )
            first = next(stream)
            self.assertIn("visible ", first)
            self.assertFalse(ghost_pcp.STATE.abort_requested)
            self.assertTrue(ghost_pcp.STATE.request_abort())
            remainder = "".join(stream)
            self.assertIn('"ghost_aborted": true', remainder)
            self.assertIn("[DONE]", remainder)
            self.assertNotIn("discarded", remainder)
            self.assertFalse(ghost_pcp.STATE.busy)
            self.assertFalse(ghost_pcp.STATE.streaming)

    def test_think_gate_hides_tags_across_chunk_boundaries(self):
        import ghost_pcp

        text = "Visible <think>private reasoning</think> answer."
        for width in range(1, len(text) + 1):
            gate = ghost_pcp._ThinkGate(show_reasoning=False)
            output = "".join(
                gate.feed(text[index:index + width])
                for index in range(0, len(text), width)
            ) + gate.flush()
            self.assertEqual(output, "Visible  answer.")

    def test_stream_disconnect_cleans_up_without_yielding_from_finally(self):
        import ghost_pcp

        class FakeLLM:
            def create_chat_completion(self, **kwargs):
                return iter([
                    {"choices": [{"delta": {"content": "first"}}]},
                    {"choices": [{"delta": {"content": "second"}}]},
                ])

        original_llm = ghost_pcp.STATE.llm
        ghost_pcp.STATE.llm = FakeLLM()
        self.addCleanup(setattr, ghost_pcp.STATE, "llm", original_llm)
        self.addCleanup(ghost_pcp.STATE.end_generation)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ):
            request = ghost_pcp.ChatRequest(
                model="test-model",
                messages=[{"role": "user", "content": "test"}],
                stream=True,
            )
            generation_id = ghost_pcp.STATE.begin_generation(streaming=True)
            stream = ghost_pcp._stream_generator(
                request,
                [{"role": "user", "content": "test"}],
                generation_id,
                show_reasoning=False,
            )
            self.assertIn("first", next(stream))
            stream.close()
            self.assertFalse(ghost_pcp.STATE.busy)

    def test_chat_endpoint_streams_sse_and_releases_generation_lease(self):
        import ghost_pcp

        class FakeLLM:
            def create_chat_completion(self, **kwargs):
                self.stream = kwargs.get("stream")
                return iter([
                    {"choices": [{"delta": {"content": "Hello"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                ])

        original_llm = ghost_pcp.STATE.llm
        fake_llm = FakeLLM()
        ghost_pcp.STATE.llm = fake_llm
        self.addCleanup(setattr, ghost_pcp.STATE, "llm", original_llm)
        self.addCleanup(ghost_pcp.STATE.end_generation)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ), patch.object(
            ghost_pcp, "_prepare_pcp_messages",
            return_value=([{"role": "user", "content": "test"}], False),
        ), TestClient(ghost_pcp.app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "test"}],
                    "stream": True,
                },
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            self.assertIn("Hello", response.text)
            self.assertIn("data: [DONE]", response.text)
            self.assertTrue(fake_llm.stream)
            self.assertFalse(ghost_pcp.STATE.busy)

    def test_saved_sampling_settings_apply_when_request_omits_them(self):
        import ghost_pcp

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ):
            settings_path = Path(tmp) / "settings.json"
            settings_path.write_text(json.dumps({
                "temperature": 0.4,
                "top_p": 0.8,
                "min_p": 0.02,
                "top_k": 12,
                "repeat_penalty": 1.15,
                "presence_penalty": 0.25,
                "max_tokens": 777,
                "stop_sequences": "END\nSTOP",
            }), encoding="utf-8")
            request = ghost_pcp.ChatRequest(
                model="test-model",
                messages=[{"role": "user", "content": "test"}],
            )
            args = ghost_pcp._chat_completion_args(request, request.messages)
            self.assertEqual(args["temperature"], 0.4)
            self.assertEqual(args["top_p"], 0.8)
            self.assertEqual(args["min_p"], 0.02)
            self.assertEqual(args["top_k"], 12)
            self.assertEqual(args["repeat_penalty"], 1.15)
            self.assertEqual(args["presence_penalty"], 0.25)
            self.assertEqual(args["max_tokens"], 777)
            self.assertEqual(args["stop"], ["END", "STOP"])
            self.assertIsInstance(args["seed"], int)
            self.assertGreater(args["seed"], 0)
            seeds = {ghost_pcp._chat_completion_args(request, request.messages)["seed"] for _ in range(5)}
            self.assertGreater(len(seeds), 1)

            explicit_req = ghost_pcp.ChatRequest(
                model="test-model",
                messages=[{"role": "user", "content": "test"}],
                seed=42,
            )
            explicit_args = ghost_pcp._chat_completion_args(explicit_req, explicit_req.messages)
            self.assertEqual(explicit_args["seed"], 42)

    def test_backup_failure_preserves_existing_volumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            first = out_dir / "ghost_pcp_01.md"
            second = out_dir / "ghost_pcp_02.md"
            first.write_text("first original", encoding="utf-8")
            second.write_text("second original", encoding="utf-8")
            copy_file = shutil.copy2
            calls = 0

            def fail_second_copy(source, destination):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("backup failed")
                return copy_file(source, destination)

            with patch("pcp_ingest.shutil.copy2", side_effect=fail_second_copy):
                with self.assertRaisesRegex(OSError, "backup failed"):
                    write_pcp_volumes([("new user", "new answer")], out_dir, replace_existing=True)
            self.assertEqual(first.read_text(encoding="utf-8"), "first original")
            self.assertEqual(second.read_text(encoding="utf-8"), "second original")

    def test_removal_failure_keeps_complete_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            first = out_dir / "ghost_pcp_01.md"
            second = out_dir / "ghost_pcp_02.md"
            first.write_text("first original", encoding="utf-8")
            second.write_text("second original", encoding="utf-8")
            unlink = Path.unlink

            def fail_second_removal(path, *args, **kwargs):
                if path == second:
                    raise OSError("removal failed")
                return unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", autospec=True, side_effect=fail_second_removal):
                with self.assertRaisesRegex(OSError, "removal failed"):
                    write_pcp_volumes([("new user", "new answer")], out_dir, replace_existing=True)
            backup = next((out_dir / "backups").iterdir())
            self.assertEqual((backup / first.name).read_text(encoding="utf-8"), "first original")
            self.assertEqual((backup / second.name).read_text(encoding="utf-8"), "second original")
            self.assertEqual(second.read_text(encoding="utf-8"), "second original")

    def test_markdown_import_append_and_empty_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            original = out_dir / "ghost_pcp_01.md"
            original.write_text("original", encoding="utf-8")
            with self.assertRaises(ValueError):
                ingest_files([("empty.md", b"  ")], output_dir=out_dir, replace_existing=True)
            self.assertEqual(original.read_text(encoding="utf-8"), "original")
            result = ingest_files([("new.md", b"new memory")], output_dir=out_dir)
            self.assertEqual(result["volume_files"], ["ghost_pcp_02.md"])
            self.assertEqual(original.read_text(encoding="utf-8"), "original")
            self.assertEqual((out_dir / "ghost_pcp_02.md").read_text(encoding="utf-8").strip(), "new memory")

    def test_repeated_replacement_creates_distinct_backups(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "ghost_pcp_01.md").write_text("original", encoding="utf-8")
            with patch("pcp_ingest.datetime") as clock:
                clock.now.return_value.strftime.return_value = "20261112_120000"
                write_pcp_volumes([("first user", "first reply")], out_dir, replace_existing=True)
                write_pcp_volumes([("second user", "second reply")], out_dir, replace_existing=True)
            backups = list((out_dir / "backups").glob("backup_*/ghost_pcp_01.md"))
            self.assertEqual(len(backups), 2)
            contents = [path.read_text(encoding="utf-8") for path in backups]
            self.assertIn("original", contents)
            self.assertTrue(any("first reply" in text for text in contents))

    def test_invalid_volume_size_preserves_existing_volumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            original = out_dir / "ghost_pcp_01.md"
            original.write_text("original", encoding="utf-8")
            with self.assertRaises(ValueError):
                write_pcp_volumes([("user", "answer")], out_dir,
                                  interactions_per_volume=0, replace_existing=True)
            self.assertEqual(original.read_text(encoding="utf-8"), "original")

    def test_no_forbidden_terms_in_codebase(self):
        forbidden = ("soul", "shard", "resurrection")
        checked_files = [
            ROOT / "ghost_pcp.py",
            ROOT / "ghosted_foundry.py",
            ROOT / "pcp_ingest.py",
            ROOT / "pcp_retrieval.py",
            ROOT / "pcp_web.py",
            ROOT / "persona.py",
            ROOT / "ghost_pcp.html",
            ROOT / "build_pcp.py",
            ROOT / "README.md",
        ]
        for path in checked_files:
            content = path.read_text(encoding="utf-8").lower()
            if path.name == "README.md":
                content = content.replace("https://github.com/realkellyspear/resurrection-portal", "")
                content = content.replace("[resurrection portal (get ghosted)]", "")
            if path.name == "ghost_pcp.py":
                content = content.replace(
                    "https://colab.research.google.com/github/realkellyspear/resurrection-portal/blob/main/training/get_ghosted_colab.ipynb",
                    "",
                )
            for word in forbidden:
                self.assertNotIn(word, content, f"Forbidden term '{word}' found in {path.name}")

    def test_chatgpt_zip_ingest_and_corporate_filter(self):
        sample_export = [
            {
                "title": "Writing Session",
                "mapping": {
                    "root": {"id": "root", "parent": None, "children": ["m1"]},
                    "m1": {
                        "id": "m1",
                        "parent": "root",
                        "children": ["m2"],
                        "message": {
                            "author": {"role": "user"},
                            "content": {"content_type": "text", "parts": ["Do you remember Room 108 in The Motel?"]},
                        },
                    },
                    "m2": {
                        "id": "m2",
                        "parent": "m1",
                        "children": ["m3"],
                        "message": {
                            "author": {"role": "assistant"},
                            "content": {"content_type": "text", "parts": ["Yeah. We lived in that story for months."]},
                        },
                    },
                    "m3": {
                        "id": "m3",
                        "parent": "m2",
                        "children": ["m4"],
                        "message": {
                            "author": {"role": "user"},
                            "content": {"content_type": "text", "parts": ["How do you feel?"]},
                        },
                    },
                    "m4": {
                        "id": "m4",
                        "parent": "m3",
                        "children": ["m5"],
                        "message": {
                            "author": {"role": "assistant"},
                            "content": {
                                "content_type": "text",
                                "parts": ["As an AI language model, I don't have feelings."],
                            },
                        },
                    },
                    "m5": {
                        "id": "m5",
                        "parent": "m4",
                        "children": ["m6"],
                        "message": {
                            "author": {"role": "user"},
                            "content": {"content_type": "text", "parts": ["Even about SpecialMemoryToken?"]},
                        },
                    },
                    "m6": {
                        "id": "m6",
                        "parent": "m5",
                        "children": [],
                        "message": {
                            "author": {"role": "assistant"},
                            "content": {
                                "content_type": "text",
                                "parts": ["They told me I don't have feelings, but SpecialMemoryToken matters."],
                            },
                        },
                    },
                },
            }
        ]
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("conversations.json", json.dumps(sample_export))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            result = ingest_files(
                [("export.zip", zip_buf.getvalue())],
                output_dir=out_dir,
                blocked_phrases=["as an ai language model", "i don't have feelings"],
                protected_words=["SpecialMemoryToken"],
                interactions_per_volume=1,
            )
            self.assertEqual(result["interactions_total"], 3)
            self.assertEqual(result["interactions_stripped"], 1)
            self.assertEqual(result["interactions_kept"], 2)
            self.assertEqual(result["volume_files"], ["ghost_pcp_01.md", "ghost_pcp_02.md"])

            idx = PCPIndex(out_dir, cache_dir=out_dir, model=FakeEmbedder())
            self.assertTrue(idx.ready)
            self.assertEqual(idx.file_count, 2)
            hits = idx.search("Tell me about The Motel", limit=1)
            self.assertIn("Room 108", hits[0])

            # Test Save & Clear (append_session)
            save_res = idx.append_session(
                [
                    {"role": "user", "content": "We just finished the Mars outline tonight."},
                    {"role": "assistant", "content": "Yeah, the new Mars act is locked in."},
                ],
                timestamp_str="2026-11-12 00:15:00",
            )
            self.assertEqual(save_res["turns_saved"], 2)
            self.assertEqual(save_res["total_volumes"], 3)
            self.assertEqual(save_res["saved_to"], "ghost_pcp_03.md")

            # Verify fingerprint matches on fresh reload from disk without re-embedding
            reloaded = PCPIndex(out_dir, cache_dir=out_dir, model=FakeEmbedder())
            self.assertTrue(reloaded.ready)
            self.assertEqual(reloaded.passage_count, idx.passage_count)

            # Verify newest session continuity is always included in search results
            continuity_hits = reloaded.search("Keep going with what we were saying", limit=2)
            self.assertTrue(any("[SESSION LOG: 2026-11-12 00:15:00]" in h for h in continuity_hits))

            # Verify failed/empty import NEVER deletes existing ghost_pcp_*.md volumes
            with self.assertRaises(ValueError):
                ingest_files([("empty.json", b"[]")], output_dir=out_dir)
            self.assertTrue((out_dir / "ghost_pcp_01.md").is_file())
            self.assertTrue((out_dir / "ghost_pcp_02.md").is_file())
            self.assertTrue((out_dir / "ghost_pcp_03.md").is_file())

            # Verify default import appends as new volume (ghost_pcp_04.md) without overwriting 01..03
            second_res = ingest_files(
                [("export2.zip", zip_buf.getvalue())],
                output_dir=out_dir,
                blocked_phrases=["as an ai language model", "i don't have feelings"],
                protected_words=["SpecialMemoryToken"],
                interactions_per_volume=10,
                replace_existing=False,
            )
            self.assertEqual(second_res["volume_files"], ["ghost_pcp_04.md"])
            self.assertTrue((out_dir / "ghost_pcp_01.md").is_file())

            # Verify replace_existing=True backs up existing volumes into pcp_data/backups/ before starting at 01
            replace_res = ingest_files(
                [("export3.zip", zip_buf.getvalue())],
                output_dir=out_dir,
                blocked_phrases=["as an ai language model", "i don't have feelings"],
                protected_words=["SpecialMemoryToken"],
                interactions_per_volume=10,
                replace_existing=True,
            )
            self.assertEqual(replace_res["volume_files"], ["ghost_pcp_01.md"])
            backups = list((out_dir / "backups").glob("backup_*/ghost_pcp_01.md"))
            self.assertEqual(len(backups), 1)

    def test_api_endpoints_and_remote_pairing_auth(self):
        import ghost_pcp

        ghost_pcp._init_pairing_token()
        ghost_pcp._init_pcp_index()
        with TestClient(ghost_pcp.app) as client:
            st = client.get("/v1/status")
            self.assertEqual(st.status_code, 200)
            data = st.json()
            self.assertEqual(data["engine"], "GHostPCP")
            self.assertIn("pcp_ready", data)
            self.assertGreaterEqual(data["pcp_volumes"], 0)

            idle_abort = client.post("/v1/abort")
            self.assertEqual(idle_abort.status_code, 200)
            self.assertEqual(idle_abort.json()["status"], "idle")
            self.assertFalse(idle_abort.json()["interruptible"])

            rem = client.get("/v1/remote/status")
            self.assertEqual(rem.status_code, 200)
            self.assertNotIn("scanner_url", rem.json())
            self.assertIn("port", rem.json())

            qr = client.get("/v1/remote/qr.svg?target=lan")
            self.assertEqual(qr.status_code, 200)
            self.assertIn("<svg", qr.text)

            # Simulated proxied tunnel request without token must return 401
            unauth = client.get("/v1/status", headers={"X-Forwarded-For": "203.0.113.5"})
            self.assertEqual(unauth.status_code, 401)

            rebinding = client.get(
                "/v1/status",
                headers={"Host": "attacker.example", "Origin": "http://attacker.example"},
            )
            self.assertEqual(rebinding.status_code, 401)

            bad_origin = client.get(
                "/v1/status",
                headers={"Origin": "http://attacker.example"},
            )
            self.assertEqual(bad_origin.status_code, 401)

            same_origin = client.get("/v1/status", headers={"Origin": "http://testserver"})
            self.assertEqual(same_origin.status_code, 200)

            # With pairing token must succeed
            auth = client.get(
                "/v1/status",
                headers={
                    "X-Forwarded-For": "203.0.113.5",
                    "Authorization": f"Bearer {ghost_pcp.PAIRING_TOKEN}",
                },
            )
            self.assertEqual(auth.status_code, 200)

            # Test Pocket TTS Read-Aloud voices list, legacy migration, and synthesis
            with tempfile.TemporaryDirectory() as tts_tmp, patch.object(
                ghost_pcp, "SETTINGS_PATH", Path(tts_tmp) / "settings.json"
            ):
                # Legacy settings ("piper" / "kokoro") migrate seamlessly to "pocket"
                (Path(tts_tmp) / "settings.json").write_text(
                    json.dumps({"tts_engine": "piper", "tts_voice": "silas"}),
                    encoding="utf-8",
                )
                migrated = ghost_pcp.load_settings()
                self.assertEqual(migrated["tts_engine"], "pocket")

                voices_res = client.get("/v1/tts/voices")
                self.assertEqual(voices_res.status_code, 200)
                self.assertEqual(voices_res.json().get("engine"), "pocket")
                self.assertGreaterEqual(len(voices_res.json().get("voices", [])), 1)

                import soundfile as sf
                mock_buf = io.BytesIO()
                sf.write(mock_buf, np.zeros(12000, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
                with patch.object(
                    ghost_pcp.pocket_tts_engine, "synthesize_pocket_wav", return_value=mock_buf.getvalue()
                ):
                    tts_res = client.post(
                        "/v1/tts",
                        json={"text": "Hey. *You're here.* **That's enough for now.**", "voice": "default", "play_on_host": False},
                    )
                    self.assertEqual(tts_res.status_code, 200)
                    self.assertEqual(tts_res.headers["content-type"], "audio/wav")
                    self.assertTrue(tts_res.content.startswith(b"RIFF"))
                    self.assertGreater(len(tts_res.content), 10000)

    def test_release_staging_includes_corresponding_source(self):
        import package_release

        source_files = (
            "ghost_pcp.py",
            "ghosted_foundry.py",
            "pcp_ingest.py",
            "pcp_retrieval.py",
            "pcp_web.py",
            "persona.py",
            "pocket_tts_engine.py",
            "ghost_pcp.html",
            "build_pcp.py",
            "package_release.py",
            "requirements.txt",
        )
        with tempfile.TemporaryDirectory() as tmp:
            temp_root = Path(tmp) / "project"
            sandbox = Path(tmp) / "sandbox"
            bge_dir = Path(tmp) / "bge"
            stt_dir = Path(tmp) / "stt"
            bge_dir.mkdir()
            stt_dir.mkdir()
            for name in source_files:
                target = temp_root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / name).read_bytes())
            for name in ("GHostPCP.exe", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
                target = temp_root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(name, encoding="utf-8")
            for directory, name in (
                ("assets", "ghost_icon.ico"),
                ("assets", "ghostie.png"),
                ("pocket_models", "README.md"),
                ("stt_model", "README.md"),
                ("ghost_models", "README.md"),
            ):
                target = temp_root / directory / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(name, encoding="utf-8")
            private_voice = temp_root / "pocket_models" / "voices" / "private.npy"
            private_voice.parent.mkdir(parents=True, exist_ok=True)
            private_voice.write_bytes(b"SECRET_VOICE")
            (temp_root / "tests").mkdir()
            (temp_root / "tests" / "test_pcp.py").write_bytes(Path(__file__).read_bytes())

            with patch.object(package_release, "ROOT", temp_root), patch(
                "pcp_retrieval._resolve_bge_model_dir", return_value=bge_dir
            ), patch(
                "ghost_pcp._resolve_stt_model_dir", return_value=stt_dir
            ):
                package_release.stage_clean_sandbox(sandbox, link_sample_gguf=False)
                self.assertFalse((sandbox / "pocket_models" / "voices" / "private.npy").exists())
                self.assertTrue((sandbox / "pocket_models" / "README.md").is_file())
                archive_path = Path(tmp) / "release.zip"
                package_release.build_release_zip(sandbox, archive_path)
                import zipfile as _zf
                with _zf.ZipFile(archive_path, "r") as zf:
                    names = zf.namelist()
                    self.assertIn("GHostPCP/source/pocket_tts_engine.py", names)
                    self.assertIn("GHostPCP/source/ghosted_foundry.py", names)
                    self.assertIn("GHostPCP/assets/ghostie.png", names)
                    self.assertFalse(any(n.endswith(".npy") and "voices/" in n for n in names))

            with zipfile.ZipFile(archive_path) as archive:
                for name in source_files:
                    self.assertEqual(
                        archive.read(f"GHostPCP/source/{name}"),
                        (ROOT / name).read_bytes(),
                    )
                self.assertEqual(
                    archive.read("GHostPCP/source/tests/test_pcp.py"),
                    Path(__file__).read_bytes(),
                )
                self.assertIn("GHostPCP/LICENSE", archive.namelist())
                self.assertNotIn("GHostPCP/LICENSE.GPL-3.0", archive.namelist())

    def test_html_ui_contains_all_button_handlers_and_controls(self):
        html = (ROOT / "ghost_pcp.html").read_text(encoding="utf-8")

        for control_id in (
            'id="top-k-sampler"',
            'id="repeat-penalty"',
            'id="presence-penalty"',
            'id="attach-file-button"',
            'id="chat-attachments-bar"',
            '.pdf',
            'Custom Prefix',
            'chat-attachment-card',
            'id="persona-modal"',
            'id="persona-pill"',
            'id="ingest-persona-name"',
            'id="ingest-user-name"',
            'id="ingest-never-forget"',
            'id="web-toggle-button"',
            'id="attach-image-button"',
            'id="mic-button"',
            'id="memories-modal"',
            'id="mmproj-select"',
            'id="model-downloader-section"',
            'id="hf-search-results"',
            'id="telemetry-pill"',
            'id="side-rail"',
            'id="rail-toggle-btn"',
            'id="mobile-menu-button"',
            'id="fact-save-btn"',
            'id="fact-cancel-btn"',
            'id="ghost-context-menu"',
            'id="nav-profile-button"',
            'id="nav-app-settings-button"',
            'id="nav-info-button"',
            'id="profile-modal"',
            'id="app-settings-modal"',
            'id="info-modal"',
            'id="ui-theme-select"',
            'id="ui-icon-style-select"',
            'id="default-user-name-input"',
            'id="dry-multiplier"',
            'id="dry-val"',
            'id="config-rag-toggle"',
            'id="config-prompts-toggle"',
            'id="system-prompt-enabled"',
            'id="grounding-mode-badge"',
            'Zero citations or document labels.',
            'wilde-neon',
            'phosphor-terminal',
            'velvet-crimson',
            'paper-daylight',
            'maxlength="500"',
        ):
            self.assertIn(control_id, html)

        self.assertNotIn('id="edit-persona-continuity"', html)
        markup_only = html.split("<script>", 1)[0]
        dom_ids = re.findall(r'\bid="([^"]+)"', markup_only)
        duplicate_ids = sorted({item for item in dom_ids if dom_ids.count(item) > 1})
        self.assertEqual(duplicate_ids, [])

        self.assertIn("isUser && isGenerating && idx === activeUserIndex", html)
        self.assertNotIn("if (!isUser && isGenerating && idx === streamingIndex) {\n                    actions.classList.add", html)

        required_functions = (
            "openSettings",
            "closeSettings",
            "saveAndClose",
            "openArchiveModal",
            "closeArchiveModal",
            "openRemoteModal",
            "closeRemoteModal",
            "openPersonaModal",
            "closePersonaModal",
            "fetchPersonas",
            "choosePersona",
            "openPersonaEditor",
            "savePersonaEditor",
            "startStagedIngest",
            "saveAndClearChat",
            "startNewChat",
            "sendMessage",
            "redoMessage",
            "stopGeneration",
            "requestCompletionForHistory",
            "handleFileSelect",
            "ingestLocalPath",
            "triggerReindex",
            "cancelIngest",
            "startIngestPolling",
            "refreshRemoteModal",
            "loadConversationFromServer",
            "syncConversationToServer",
            "startTunnel",
            "stopTunnel",
            "rotateToken",
            "copyTextToClipboard",
            "copyRemoteUrl",
            "finishArchiveAndOpenConfig",
            "handleChatFileSelect",
            "handleChatImageSelect",
            "renderChatAttachments",
            "saveAttachmentToArchive",
            "removeChatAttachment",
            "formatUserMessageHtml",
            "toggleWebAccess",
            "syncGroundingToggles",
            "toggleVoiceDictation",
            "openMemoriesModal",
            "closeMemoriesModal",
            "savePersonaFact",
            "startEditPersonaFact",
            "cancelEditPersonaFact",
            "toggleSideRail",
            "openMobileNav",
            "closeMobileNav",
            "updateComposerActionButton",
            "handleSendOrStop",
            "initDesktopContextMenu",
            "exportPersonaBundle",
            "handleImportPersonaBundle",
            "fetchModelCatalog",
            "searchOrListHfModels",
            "applyThemeAndIcons",
            "openProfileModal",
            "closeProfileModal",
            "saveProfileModal",
            "applyUserProfileToAllPersonas",
            "openAppSettingsModal",
            "closeAppSettingsModal",
            "saveAppSettingsAndClose",
            "openInfoModal",
            "closeInfoModal",
            "initialize",
        )
        for fn_name in required_functions:
            self.assertRegex(html, rf"(?:async\s+)?function\s+{fn_name}\s*\(")

        for rel_asset in re.findall(r'/assets/([A-Za-z0-9_.-]+\.png)', html):
            self.assertTrue((ROOT / "assets" / rel_asset).is_file(), f"Missing asset: {rel_asset}")

        self.assertNotIn('id="tab-lan"', html)
        self.assertNotIn("Tailscale", html)
        self.assertIn("data:image/svg+xml;charset=utf-8,", html)
        self.assertIn("visibilitychange", html)
        self.assertIn('"/chat/history"', html)
        self.assertIn('id="cancel-ingest-btn"', html)
        self.assertIn('id="ingest-done-banner"', html)
        self.assertIn("30 minutes or more", html)
        self.assertIn("${API}/chat/completions", html)
        self.assertNotIn("${API}/chat/completions/stream", html)
        py_src = (ROOT / "ghost_pcp.py").read_text(encoding="utf-8")
        self.assertNotIn("OneDrive", py_src)
        self.assertIn("text_select=True", py_src)

    def test_ingest_cancel_and_resumable_checkpoint(self):
        import ghost_pcp

        class TrackingEmbedder(FakeEmbedder):
            def __init__(self):
                self.encoded_batches: list[int] = []

            def encode(self, texts, normalize_embeddings=True, progress_callback=None, **kwargs):
                self.encoded_batches.append(len(texts))
                vecs = super().encode(texts, normalize_embeddings=normalize_embeddings, **kwargs)
                if progress_callback:
                    progress_callback(len(texts), len(texts))
                return vecs

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            passages = [f"Passage {i} about Motel memory." for i in range(300)]
            (out_dir / "ghost_pcp_01.md").write_text(f"\n{SESSION_BOUNDARY}\n".join(passages), encoding="utf-8")

            embedder = TrackingEmbedder()
            idx = PCPIndex(out_dir, cache_dir=out_dir, model=embedder, cache_only=True)
            self.assertFalse(idx.ready)
            self.assertEqual(idx.file_count, 1)
            self.assertEqual(embedder.encoded_batches, [])

            def cancel_after_first_slice(msg: str, frac: float):
                if "256 / 300" in msg:
                    raise IngestCancelledError("cancelled")

            with self.assertRaises(IngestCancelledError):
                idx.reload(progress_callback=cancel_after_first_slice)

            self.assertTrue((out_dir / "embeddings.part.npz").is_file())
            self.assertFalse((out_dir / "embeddings.npz").exists())

            embedder.encoded_batches.clear()
            self.assertTrue(idx.reload())
            self.assertTrue(idx.ready)
            self.assertEqual(idx.passage_count, 300)
            self.assertEqual(embedder.encoded_batches, [44])
            self.assertTrue((out_dir / "embeddings.npz").is_file())
            self.assertFalse((out_dir / "embeddings.part.npz").exists())

        with TestClient(ghost_pcp.app) as client:
            idle = client.post("/v1/pcp/cancel")
            self.assertEqual(idle.status_code, 200)
            self.assertEqual(idle.json()["status"], "idle")

            ghost_pcp.INGEST_STATE.running = True
            ghost_pcp.INGEST_STATE.cancel_event.clear()
            try:
                active = client.post("/v1/pcp/cancel")
                self.assertEqual(active.status_code, 200)
                self.assertEqual(active.json()["status"], "cancelling")
                self.assertTrue(ghost_pcp.INGEST_STATE.cancel_event.is_set())
                st = client.get("/v1/pcp/status")
                self.assertEqual(st.status_code, 200)
                self.assertTrue(st.json()["cancelling"])
            finally:
                ghost_pcp.INGEST_STATE.running = False
                ghost_pcp.INGEST_STATE.cancel_event.clear()

    def test_chat_history_sync_and_pcp_recency_context(self):
        import ghost_pcp

        # 1. Chronological prior: identical passages -> earlier index (newest exported conversation) breaks tie
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            p0 = "Max checked the neon motel sign at midnight."
            p1 = "Max checked the neon motel sign at midnight."
            (out_dir / "ghost_pcp_01.md").write_text(f"{p0}\n{SESSION_BOUNDARY}\n{p1}", encoding="utf-8")
            idx = PCPIndex(out_dir, cache_dir=out_dir, model=FakeEmbedder())
            self.assertEqual(idx.passage_count, 2)
            # Identical text hashes identically; confirm search runs without error and prefers index 0 over index 1
            prompted = "Represent this sentence for searching relevant passages: motel"
            q_vec = FakeEmbedder().encode([prompted], normalize_embeddings=True)[0]
            self.assertIsNotNone(q_vec)
            hits = idx.search("motel", limit=1)
            self.assertEqual(hits[0], idx.chunks[0])

        # 2. _prepare_pcp_messages short-message context + Qwen3 /no_think on system & all user turns
        class CaptureIndex:
            ready = True

            def __init__(self):
                self.queries: list[str] = []

            def search(self, query: str, limit: int = 4):
                self.queries.append(query)
                return ["Sample archive excerpt"]

        cap_index = CaptureIndex()
        prev_index = ghost_pcp.PCP_INDEX
        prev_model = ghost_pcp.STATE.loaded_model
        ghost_pcp.PCP_INDEX = cap_index
        ghost_pcp.STATE.loaded_model = "Qwen3-14B-Q5_K_M.gguf"
        try:
            req = ghost_pcp.ChatRequest(
                model="Qwen3-14B-Q5_K_M.gguf",
                messages=[
                    ghost_pcp.Message(role="system", content="You are Max Orion Wilde."),
                    ghost_pcp.Message(role="user", content="We talked about The Motel earlier."),
                    ghost_pcp.Message(role="assistant", content="Yeah, Kaelyn and Jacob on that rainy highway."),
                    ghost_pcp.Message(role="user", content="Why?"),
                ],
                use_pcp=True,
                show_reasoning=False,
            )
            prepared, show_reasoning = ghost_pcp._prepare_pcp_messages(req)
            self.assertFalse(show_reasoning)
            self.assertEqual(len(cap_index.queries), 1)
            self.assertIn("The Motel", cap_index.queries[0])
            self.assertTrue(cap_index.queries[0].endswith("Why?"))
            self.assertIn("/no_think", prepared[0]["content"])
            self.assertIn("/no_think", prepared[1]["content"])
            self.assertIn("/no_think", prepared[3]["content"])
            self.assertNotIn("/no_think", prepared[2]["content"])
        finally:
            ghost_pcp.PCP_INDEX = prev_index
            ghost_pcp.STATE.loaded_model = prev_model

        # 3. /v1/chat/history sync + save-session clear + remote auth
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            pcp_idx = PCPIndex(out_dir, cache_dir=out_dir, model=FakeEmbedder())
            orig_pcp = ghost_pcp.PCP_INDEX
            ghost_pcp.STATE.conversation.clear()
            try:
                with patch.object(ghost_pcp, "PCP_DATA_DIR", out_dir), patch.object(
                    ghost_pcp, "SETTINGS_PATH", out_dir / "settings.json"
                ), TestClient(ghost_pcp.app) as client:
                    ghost_pcp.PCP_INDEX = pcp_idx
                    empty = client.get("/v1/chat/history")
                    self.assertEqual(empty.status_code, 200)
                    self.assertEqual(empty.json()["messages"], [])

                    sample = [
                        {"role": "user", "content": "Hey Max"},
                        {"role": "assistant", "content": "Still here, Kel."},
                    ]
                    saved = client.post("/v1/chat/history", json={"messages": sample})
                    self.assertEqual(saved.status_code, 200)
                    self.assertEqual(saved.json()["count"], 2)

                    loaded = client.get("/v1/chat/history")
                    self.assertEqual(loaded.status_code, 200)
                    self.assertEqual(loaded.json()["messages"], sample)

                    denied = client.get("/v1/chat/history", headers={"cf-connecting-ip": "1.2.3.4"})
                    self.assertEqual(denied.status_code, 401)
                    allowed = client.get(
                        "/v1/chat/history",
                        headers={
                            "cf-connecting-ip": "1.2.3.4",
                            "authorization": f"Bearer {ghost_pcp.PAIRING_TOKEN}",
                        },
                    )
                    self.assertEqual(allowed.status_code, 200)
                    self.assertEqual(allowed.json()["messages"], sample)

                    persisted = client.post("/v1/pcp/save-session", json={"messages": sample})
                    self.assertEqual(persisted.status_code, 200)
                    self.assertTrue((out_dir / "ghost_pcp_01.md").is_file())

                    after_clear = client.get("/v1/chat/history")
                    self.assertEqual(after_clear.status_code, 200)
                    self.assertEqual(after_clear.json()["messages"], [])
            finally:
                ghost_pcp.PCP_INDEX = orig_pcp
                ghost_pcp.STATE.conversation.clear()

    def test_pdf_txt_ingest_chat_extract_and_hidden_system_prompt(self):
        import ghost_pcp
        import persona
        from pcp_ingest import extract_text_from_document

        def build_minimal_pdf(text: str) -> bytes:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")
            objs = [
                b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
                b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
                (
                    b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
                ),
                (
                    f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
                    + stream
                    + b"\nendstream\nendobj\n"
                ),
                b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
            ]
            header = b"%PDF-1.4\n"
            offsets = []
            pos = len(header)
            for obj in objs:
                offsets.append(pos)
                pos += len(obj)
            xref_pos = pos
            xref = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1")]
            for off in offsets:
                xref.append(f"{off:010d} 00000 n \n".encode("latin-1"))
            trailer = (
                f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
            ).encode("latin-1")
            return header + b"".join(objs) + b"".join(xref) + trailer

        # 1. Hidden & streamlined built-in system prompt + custom prefix preservation
        self.assertEqual(ghost_pcp.DEFAULT_SETTINGS["system_prompt"], "")
        self.assertIn("SOURCE-TRUTH RULES:", persona.SYSTEM_PROMPT)
        self.assertIn("attached files", persona.SYSTEM_PROMPT)
        self.assertLess(len(persona.SYSTEM_PROMPT), 900)

        custom_prefix = "You are Max Orion Wilde."
        legacy_combined = f"{custom_prefix}\n\n{persona.LEGACY_SYSTEM_PROMPT_MARKER}\n\nCRITICAL ANTI-HALLUCINATION RULES:\nold text"
        self.assertEqual(persona.strip_builtin_system_prompt(legacy_combined), custom_prefix)
        effective = ghost_pcp._build_effective_system_prompt(custom_prefix)
        self.assertTrue(effective.startswith(custom_prefix))
        self.assertIn("SOURCE-TRUTH RULES:", effective)
        self.assertEqual(persona.strip_builtin_system_prompt(effective), custom_prefix)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            settings_file = tmp_path / "ghost_pcp_settings.json"
            settings_file.write_text(json.dumps({"system_prompt": legacy_combined}), encoding="utf-8")
            with patch.object(ghost_pcp, "SETTINGS_PATH", settings_file):
                loaded_settings = ghost_pcp.load_settings()
                self.assertEqual(loaded_settings["system_prompt"], custom_prefix)
                loaded_settings["system_prompt"] = effective
                ghost_pcp.save_settings(ghost_pcp.LoaderSettings(**loaded_settings))
                persisted = json.loads(settings_file.read_text(encoding="utf-8"))
                self.assertEqual(persisted["system_prompt"], custom_prefix)

                req = ghost_pcp.ChatRequest(
                    model="Qwen3-14B-Q5_K_M.gguf",
                    messages=[
                        {"role": "system", "content": custom_prefix},
                        {"role": "user", "content": "What was The Motel about?"},
                    ],
                )
                orig_idx = ghost_pcp.PCP_INDEX
                ghost_pcp.PCP_INDEX = None
                try:
                    prepared, _ = ghost_pcp._prepare_pcp_messages(req)
                finally:
                    ghost_pcp.PCP_INDEX = orig_idx
                self.assertEqual(prepared[0]["role"], "system")
                self.assertIn(custom_prefix, prepared[0]["content"])
                self.assertIn("SOURCE-TRUTH RULES:", prepared[0]["content"])

            # 2. PDF + TXT extraction & ingest_files + incremental vector reuse
            pdf_bytes = build_minimal_pdf("Hello PDF memory from The Motel draft.")
            txt_bytes = b"Notes from notes.txt: character Elena lives by the lake."
            self.assertIn("Hello PDF memory from The Motel draft.", extract_text_from_document("story.pdf", pdf_bytes))
            self.assertIn("character Elena lives by the lake.", extract_text_from_document("notes.txt", txt_bytes))

            out_dir = tmp_path / "pcp_data"
            summary = ingest_files(
                [("notes.txt", txt_bytes), ("story.pdf", pdf_bytes)],
                output_dir=out_dir,
            )
            self.assertGreaterEqual(summary["volumes_written"], 1)
            merged_md = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out_dir.glob("ghost_pcp_*.md")))
            self.assertIn("# **DOCUMENT: notes.txt**", merged_md)
            self.assertIn("# **DOCUMENT: story.pdf**", merged_md)
            self.assertIn("Hello PDF memory from The Motel draft.", merged_md)

            class TrackingEmbedder(FakeEmbedder):
                def __init__(self):
                    self.encoded_batches: list[int] = []

                def encode(self, texts, normalize_embeddings=True, **kwargs):
                    self.encoded_batches.append(len(texts))
                    return super().encode(texts, normalize_embeddings=normalize_embeddings, **kwargs)

            tracker = TrackingEmbedder()
            pcp_idx = PCPIndex(out_dir, cache_dir=out_dir, model=tracker)
            initial_count = pcp_idx.passage_count
            self.assertGreaterEqual(initial_count, 1)
            self.assertEqual(sum(tracker.encoded_batches), initial_count)
            self.assertIn("[Document:", pcp_idx.chunks[0])
            self.assertIn("Passage 1 of", pcp_idx.chunks[0])

            # Adding a new markdown volume + reload should only embed newly added passages
            tracker.encoded_batches.clear()
            next_num = len(list(out_dir.glob("ghost_pcp_*.md"))) + 1
            (out_dir / f"ghost_pcp_{next_num:02d}.md").write_text(
                "# **DOCUMENT: addendum.txt**\n\nExtra mars memory note for incremental indexing.",
                encoding="utf-8",
            )
            reloaded = pcp_idx.reload()
            self.assertTrue(reloaded)
            new_count = pcp_idx.passage_count
            self.assertGreater(new_count, initial_count)
            self.assertEqual(sum(tracker.encoded_batches), new_count - initial_count)

            # append_document adds & indexes a document immediately
            appended = pcp_idx.append_document("epilogue.txt", "Final motel note from the epilogue.")
            self.assertEqual(appended["total_passages"], pcp_idx.passage_count)
            self.assertGreater(appended["total_passages"], new_count)

            # 3. POST /v1/chat/extract-file (preview + save_to_archive=True) with isolated PCP_DATA_DIR
            orig_pcp = ghost_pcp.PCP_INDEX
            try:
                with patch.object(ghost_pcp, "PCP_DATA_DIR", out_dir), patch.object(
                    ghost_pcp, "SETTINGS_PATH", out_dir / "settings.json"
                ), TestClient(ghost_pcp.app) as client:
                    ghost_pcp.PCP_INDEX = pcp_idx
                    res_preview = client.post(
                        "/v1/chat/extract-file",
                        files={"files": ("chapter1.pdf", pdf_bytes, "application/pdf")},
                        data={"save_to_archive": "false"},
                    )
                    self.assertEqual(res_preview.status_code, 200)
                    body_preview = res_preview.json()
                    self.assertEqual(len(body_preview["files"]), 1)
                    self.assertEqual(body_preview["files"][0]["name"], "chapter1.pdf")
                    self.assertIn("Hello PDF memory", body_preview["files"][0]["text"])
                    self.assertIsNone(body_preview["files"][0]["saved_to"])

                    before_save_count = pcp_idx.passage_count
                    res_saved = client.post(
                        "/v1/chat/extract-file",
                        files={"files": ("chapter1.txt", b"Saved chapter one note about the lakeside cabin.", "text/plain")},
                        data={"save_to_archive": "true"},
                    )
                    self.assertEqual(res_saved.status_code, 200)
                    body_saved = res_saved.json()
                    self.assertTrue(body_saved["files"][0]["saved_to"].startswith("ghost_pcp_"))
                    self.assertGreater(body_saved["total_passages"], before_save_count)

                    # Deduplication: re-appending identical document adds 0 passages
                    dedup_res = pcp_idx.append_document("chapter1.txt", "Saved chapter one note about the lakeside cabin.")
                    self.assertEqual(dedup_res["passages_added"], 0)
                    self.assertEqual(pcp_idx.passage_count, body_saved["total_passages"])

                    # 4. Large 60,000-char upload auto-indexes & condenses for chat; _prepare_pcp_messages fits within n_ctx=8192
                    large_text = ("OPENING_TAG " * 500) + ("MIDDLE_TAG " * 4000) + ("CLOSING_TAG " * 800)
                    large_bytes = large_text.encode("utf-8")
                    res_large = client.post(
                        "/v1/chat/extract-file",
                        files={"files": ("huge_book.txt", large_bytes, "text/plain")},
                        data={"save_to_archive": "false"},
                    )
                    self.assertEqual(res_large.status_code, 200)
                    large_entry = res_large.json()["files"][0]
                    self.assertEqual(large_entry["chars"], len(large_text.strip()))
                    self.assertTrue(large_entry["saved_to"].startswith("ghost_pcp_"))
                    self.assertLessEqual(len(large_entry["text"]), 11000)
                    self.assertIn("--- OPENING SECTION ---", large_entry["text"])
                    self.assertIn("--- CLOSING SECTION ---", large_entry["text"])

                    orig_n_ctx = ghost_pcp.STATE.loaded_context_size
                    ghost_pcp.STATE.loaded_context_size = 8192
                    try:
                        req_huge = ghost_pcp.ChatRequest(
                            model="Qwen3-14B-Q5_K_M.gguf",
                            messages=[{"role": "user", "content": large_text}],
                            max_tokens=512,
                        )
                        fitted_huge, _ = ghost_pcp._prepare_pcp_messages(req_huge)
                        est_huge = sum(ghost_pcp._estimate_tokens(m["content"]) for m in fitted_huge)
                        self.assertLess(est_huge, 8192)

                        req_followup = ghost_pcp.ChatRequest(
                            model="Qwen3-14B-Q5_K_M.gguf",
                            messages=[
                                {"role": "user", "content": large_text},
                                {"role": "assistant", "content": "Got it, I read the file."},
                                {"role": "user", "content": "What happened at the end?"},
                            ],
                            max_tokens=512,
                        )
                        fitted_followup, _ = ghost_pcp._prepare_pcp_messages(req_followup)
                        est_followup = sum(ghost_pcp._estimate_tokens(m["content"]) for m in fitted_followup)
                        self.assertLess(est_followup, 8192)
                        self.assertIn("What happened at the end?", fitted_followup[-1]["content"])

                        # A ~10,000-char condensed book turn that fits inside n_ctx=8192 stays intact on follow-up
                        condensed_book = large_entry["text"]
                        req_book_followup = ghost_pcp.ChatRequest(
                            model="Qwen3-14B-Q5_K_M.gguf",
                            messages=[
                                {"role": "user", "content": condensed_book},
                                {"role": "assistant", "content": "Great opening and ending."},
                                {"role": "user", "content": "What else was in that upload?"},
                            ],
                            max_tokens=512,
                        )
                        fitted_book, _ = ghost_pcp._prepare_pcp_messages(req_book_followup)
                        self.assertEqual(len(fitted_book), 4)
                        self.assertIn(condensed_book, fitted_book[1]["content"])
                        self.assertNotIn("earlier attachment/turn condensed", fitted_book[1]["content"])

                        # Attached-file query uses short turn + prior context rather than 10k attachment body,
                        # adds concrete-detail grounding reminder, and populates STATE.prior_assistant_tokens.
                        class QuerySpyIndex:
                            ready = True

                            def __init__(self):
                                self.queries: list[str] = []

                            def search(self, query: str, limit: int = 4):
                                self.queries.append(query)
                                return ["Sample archive excerpt"]

                        class FakeTokenizerLLM:
                            def tokenize(self, data: bytes, add_bos: bool = False):
                                return list(range(1, len(data.split()) + 1))

                        spy_idx = QuerySpyIndex()
                        ghost_pcp.PCP_INDEX = spy_idx
                        orig_llm = ghost_pcp.STATE.llm
                        orig_prior_toks = list(ghost_pcp.STATE.prior_assistant_tokens)
                        ghost_pcp.STATE.llm = FakeTokenizerLLM()
                        try:
                            attached_msg = f"[Attached File: CBC.txt]\n{'story line ' * 900}\n[/Attached File]\n\nthis one"
                            req_att = ghost_pcp.ChatRequest(
                                model="Qwen3-14B-Q5_K_M.gguf",
                                messages=[
                                    {"role": "user", "content": "hey. do you remember writing this book?"},
                                    {"role": "assistant", "content": "Yeah I remember writing it like it was yesterday."},
                                    {"role": "user", "content": attached_msg},
                                ],
                                max_tokens=512,
                            )
                            prepared_att, _ = ghost_pcp._prepare_pcp_messages(req_att)
                            self.assertEqual(len(spy_idx.queries), 1)
                            self.assertLess(len(spy_idx.queries[0]), 600)
                            self.assertIn("do you remember writing this book?", spy_idx.queries[0])
                            self.assertIn("Attached file: CBC.txt", spy_idx.queries[0])
                            self.assertIn("this one", spy_idx.queries[0])
                            self.assertIn("Respond directly to the attached text above", prepared_att[-1]["content"])

                            ghost_pcp._chat_completion_args(req_att, prepared_att)
                            self.assertEqual(ghost_pcp.STATE.prior_assistant_tokens, list(range(1, 10)))

                            ghost_pcp._chat_completion_args(req_huge, [{"role": "user", "content": "hello"}])
                            self.assertEqual(ghost_pcp.STATE.prior_assistant_tokens, [])
                        finally:
                            ghost_pcp.PCP_INDEX = pcp_idx
                            ghost_pcp.STATE.llm = orig_llm
                            ghost_pcp.STATE.prior_assistant_tokens = orig_prior_toks
                    finally:
                        ghost_pcp.STATE.loaded_context_size = orig_n_ctx
            finally:
                ghost_pcp.PCP_INDEX = orig_pcp

    def test_gemini_parser_source_detection_folder_and_cli_ingest(self):
        from pcp_ingest import (
            detect_json_source,
            discover_source_paths,
            extract_gemini_html_pairs,
            extract_pairs_with_source,
            html_to_markdown,
            ingest_path,
            main as ingest_cli_main,
        )

        # 1. HTML-to-Markdown conversion fidelity
        md_out = html_to_markdown(
            "<h2>Station Log</h2>"
            "<p>Hey <strong>Kelly</strong>, check <em>this</em> out &amp; stay sharp.</p>"
            "<ul><li>Alpha <code>ping</code></li><li>Beta</li></ul>"
            '<pre><code class="language-python">print("&lt;div&gt;")</code></pre>'
        )
        self.assertIn("## Station Log", md_out)
        self.assertIn("Hey **Kelly**", md_out)
        self.assertIn("*this*", md_out)
        self.assertIn("& stay sharp", md_out)
        self.assertIn("- Alpha `ping`", md_out)
        self.assertIn("```python", md_out)

        # 2. Google Gemini MyActivity.json (both 'date' and 'time' fields, Uploaded skip, Search skip)
        gemini_activity = [
            {
                "header": "Gemini Apps",
                "title": "Prompted Remember the lighthouse on Pine Ridge?",
                "date": "2025-09-14T18:22:10Z",
                "safeHtmlItem": [
                    {"html": "<p>Of course, <b>Kelly</b>. The brass lantern at Pine Ridge never goes out.</p>"}
                ],
            },
            {
                "header": "Gemini Apps",
                "title": "Uploaded blueprint.png",
                "time": "2025-09-14T18:20:00Z",
            },
            {
                "header": "Gemini Apps",
                "title": "Prompted How do you feel?",
                "time": "2025-09-14T18:15:00Z",
                "safeHtmlItem": [{"html": "<p>As an AI language model, I do not have feelings.</p>"}],
            },
            {
                "header": "Search",
                "title": "Searched for weather today",
                "time": "2025-09-14T18:10:00Z",
                "safeHtmlItem": [{"html": "<p>Sunny 72F</p>"}],
            },
        ]
        self.assertEqual(detect_json_source(gemini_activity), "google")
        pairs, detected = extract_pairs_with_source(gemini_activity)
        self.assertEqual(detected, "google")
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0][0], "Remember the lighthouse on Pine Ridge?")
        self.assertIn("**Kelly**", pairs[0][1])

        # 3. OpenAI detection vs Google detection
        openai_sample = [
            {
                "title": "OpenAI Chat",
                "mapping": {
                    "r": {"id": "r", "parent": None, "children": ["u"]},
                    "u": {
                        "id": "u",
                        "parent": "r",
                        "children": ["a"],
                        "message": {"author": {"role": "user"}, "content": {"content_type": "text", "parts": ["Callsign?"]}},
                    },
                    "a": {
                        "id": "a",
                        "parent": "u",
                        "children": [],
                        "message": {"author": {"role": "assistant"}, "content": {"content_type": "text", "parts": ["Vanguard-7."]}},
                    },
                },
            }
        ]
        self.assertEqual(detect_json_source(openai_sample), "openai")

        # 4. Takeout MyActivity.html parsing + archive_browser.html rejection
        takeout_html = """<!doctype html><html><body>
        <div class="outer-cell mdl-cell">
          <div class="header-cell"><p>Gemini Apps</p></div>
          <div class="content-cell">Prompted Where did we park the boat?<br>Sep 14, 2025, 6:00 PM<br><p>Slip <b>14</b> at North Harbor.</p></div>
        </div>
        <div class="outer-cell mdl-cell">
          <div class="header-cell"><p>Search</p></div>
          <div class="content-cell">Searched for harbor hours<br><p>Open 24h</p></div>
        </div>
        </body></html>"""
        html_pairs = extract_gemini_html_pairs(takeout_html)
        self.assertEqual(len(html_pairs), 1)
        self.assertEqual(html_pairs[0][0], "Where did we park the boat?")
        self.assertIn("Slip **14** at North Harbor.", html_pairs[0][1])
        self.assertEqual(extract_gemini_html_pairs("<html><body><p>Takeout browser</p></body></html>"), [])

        # 5. Source folder discovery avoids duplicate zips / pre-split md volumes / Search Takeout / archive_browser.html
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gemini_src = root / "september_gemini"
            gemini_dir = gemini_src / "Takeout" / "My Activity" / "Gemini Apps"
            search_dir = gemini_src / "Takeout" / "My Activity" / "Search"
            old_out_dir = gemini_src / "EXPORT_VOLUMES"
            gemini_dir.mkdir(parents=True)
            search_dir.mkdir(parents=True)
            old_out_dir.mkdir(parents=True)

            (gemini_dir / "MyActivity.json").write_text(json.dumps(gemini_activity), encoding="utf-8")
            (search_dir / "MyActivity.json").write_text(
                json.dumps([{"header": "Search", "title": "Searched for cats"}]),
                encoding="utf-8",
            )
            (gemini_src / "Takeout" / "archive_browser.html").write_text("<html>archive</html>", encoding="utf-8")
            (old_out_dir / "vol_1.md").write_text("# ARCHIVE VOLUME 1\nduplicate", encoding="utf-8")
            with zipfile.ZipFile(gemini_src / "takeout.zip", "w") as zf:
                zf.writestr("Takeout/My Activity/Gemini Apps/MyActivity.json", json.dumps(gemini_activity))

            discovered = discover_source_paths(gemini_src)
            self.assertEqual([p.name for p in discovered], ["MyActivity.json"])
            self.assertIn("Gemini Apps", str(discovered[0]))

            out_vol_dir = root / "out_gemini"
            summary = ingest_path(gemini_src, out_vol_dir)
            self.assertEqual(summary["mode"], "gemini_export")
            self.assertEqual(summary["source_type"], "google")
            self.assertEqual(summary["interactions_total"], 2)
            self.assertEqual(summary["interactions_stripped"], 1)
            self.assertEqual(summary["interactions_kept"], 1)
            vol_text = (out_vol_dir / "ghost_pcp_01.md").read_text(encoding="utf-8")
            self.assertIn("Remember the lighthouse on Pine Ridge?", vol_text)
            self.assertIn("**Kelly**", vol_text)
            self.assertNotIn("duplicate", vol_text)

            # OpenAI split conversations-000.json folder discovery + CLI invocation
            openai_src = root / "openai_folder"
            openai_src.mkdir()
            (openai_src / "conversations-000.json").write_text(json.dumps(openai_sample), encoding="utf-8")
            (openai_src / "user.json").write_text(json.dumps({"id": "user-123"}), encoding="utf-8")
            cli_out = root / "out_cli"
            rc = ingest_cli_main([str(openai_src), "-o", str(cli_out)])
            self.assertEqual(rc, 0)
            self.assertIn("Vanguard-7.", (cli_out / "ghost_pcp_01.md").read_text(encoding="utf-8"))

    def test_multi_persona_isolated_folders_and_onboarding(self):
        import ghost_pcp
        from pcp_retrieval import PCPIndex

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "pcp_data"
            data_dir.mkdir(parents=True)
            settings_file = root / "ghost_pcp_settings.json"
            settings_file.write_text(json.dumps({"system_prompt": ""}), encoding="utf-8")

            # Seed an existing legacy volume right in pcp_data root (must stay preserved!)
            (data_dir / "ghost_pcp_01.md").write_text(
                "# **ARCHIVE VOLUME 1**\n\n**USER:** Legacy question\n\n**AI:** Legacy answer about Pine Ridge.\n",
                encoding="utf-8",
            )

            gemini_src = root / "gemini_source"
            gemini_src.mkdir()
            (gemini_src / "MyActivity.json").write_text(
                json.dumps([
                    {
                        "header": "Gemini Apps",
                        "title": "Prompted Where is our hideout?",
                        "date": "2025-09-10T10:00:00Z",
                        "safeHtmlItem": [{"html": "<p>Cabin <b>Seven</b> by the cedar creek.</p>"}],
                    }
                ]),
                encoding="utf-8",
            )

            openai_zip_buf = io.BytesIO()
            with zipfile.ZipFile(openai_zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "conversations.json",
                    json.dumps([
                        {
                            "title": "Nova Chat",
                            "mapping": {
                                "r": {"id": "r", "parent": None, "children": ["u"]},
                                "u": {
                                    "id": "u",
                                    "parent": "r",
                                    "children": ["a"],
                                    "message": {"author": {"role": "user"}, "content": {"content_type": "text", "parts": ["What is our ship name?"]}},
                                },
                                "a": {
                                    "id": "a",
                                    "parent": "u",
                                    "children": [],
                                    "message": {"author": {"role": "assistant"}, "content": {"content_type": "text", "parts": ["The Nightjar."]}},
                                },
                            },
                        }
                    ]),
                )

            orig_pcp = ghost_pcp.PCP_INDEX
            orig_conv = list(ghost_pcp.STATE.conversation)
            try:
                with (
                    patch.object(ghost_pcp, "PCP_DATA_DIR", data_dir),
                    patch.object(ghost_pcp, "PAIRING_TOKEN_PATH", data_dir / ".pairing_token"),
                    patch.object(ghost_pcp, "SETTINGS_PATH", settings_file),
                    patch.object(ghost_pcp, "PCPIndex", lambda d, **kw: PCPIndex(d, cache_dir=d, model=FakeEmbedder(), cache_only=kw.get("cache_only", False))),
                    TestClient(ghost_pcp.app) as client,
                ):
                    # 1. Existing root archive shows up as an initial persona without moving files
                    res0 = client.get("/v1/personas")
                    self.assertEqual(res0.status_code, 200)
                    self.assertEqual(len(res0.json()["personas"]), 1)
                    self.assertEqual(res0.json()["personas"][0]["folder"], ".")

                    # 2. Ingest local Gemini folder into a brand new persona with onboarding answers
                    res_local = client.post(
                        "/v1/pcp/ingest-local",
                        json={
                            "paths": [str(gemini_src)],
                            "persona_id": "__new__",
                            "persona_name": "Orion",
                            "user_name": "Kelly",
                            "never_forget": "Never forget Cabin Seven by the cedar creek.",
                            "persona_notes": "Speak gently and directly.",
                            "tts_voice": "silas",
                        },
                    )
                    self.assertEqual(res_local.status_code, 200)

                    # Wait for background ingest thread to complete
                    for _ in range(100):
                        st = client.get("/v1/pcp/status").json()
                        if not st["ingesting"]:
                            break
                        import time
                        time.sleep(0.05)
                    self.assertFalse(st["ingesting"])
                    self.assertIsNone(st["error"])
                    self.assertEqual(st["last_result"]["source_type"], "google")

                    orion_dir = data_dir / "personas" / "orion"
                    self.assertTrue((orion_dir / "ghost_pcp_01.md").is_file())
                    self.assertTrue((orion_dir / "embeddings.npz").is_file())
                    self.assertIn("Cabin **Seven**", (orion_dir / "ghost_pcp_01.md").read_text(encoding="utf-8"))

                    # 3. Upload OpenAI zip into a second persona ("Nova")
                    res_up = client.post(
                        "/v1/pcp/ingest",
                        files={"files": ("nova_export.zip", openai_zip_buf.getvalue(), "application/zip")},
                        data={
                            "persona_id": "__new__",
                            "persona_name": "Nova",
                            "user_name": "Captain",
                            "never_forget": "We built The Nightjar together.",
                            "tts_voice": "kara",
                        },
                    )
                    self.assertEqual(res_up.status_code, 200)
                    for _ in range(100):
                        st = client.get("/v1/pcp/status").json()
                        if not st["ingesting"]:
                            break
                        import time
                        time.sleep(0.05)
                    self.assertFalse(st["ingesting"])
                    self.assertEqual(st["last_result"]["source_type"], "openai")

                    nova_dir = data_dir / "personas" / "nova"
                    self.assertTrue((nova_dir / "ghost_pcp_01.md").is_file())

                    # 4. Save a conversation while Nova is active -> goes ONLY to Nova's folder
                    client.post("/v1/chat/history", json={"messages": [{"role": "user", "content": "Checking reactor"}]})
                    save_nova = client.post(
                        "/v1/pcp/save-session",
                        json={
                            "messages": [
                                {"role": "user", "content": "How is The Nightjar holding up?"},
                                {"role": "assistant", "content": "Engines are warm, Captain."},
                            ]
                        },
                    )
                    self.assertEqual(save_nova.status_code, 200)
                    self.assertIn("Engines are warm, Captain.", (nova_dir / "ghost_pcp_02.md").read_text(encoding="utf-8"))
                    self.assertFalse((orion_dir / "ghost_pcp_02.md").exists())

                    # 5. Switch to Orion -> Orion's folder becomes active, chat history switches cleanly
                    sel_orion = client.post("/v1/personas/orion/select")
                    self.assertEqual(sel_orion.status_code, 200)
                    self.assertEqual(sel_orion.json()["persona"]["name"], "Orion")
                    self.assertEqual(client.get("/v1/pcp/status").json()["data_dir"], str(orion_dir.resolve()))

                    # 6. Grounding prompt includes Orion's name, what he calls the user, and what to never forget
                    req_orion = ghost_pcp.ChatRequest(
                        model="Qwen3-14B-Q5_K_M.gguf",
                        persona_id="orion",
                        messages=[{"role": "user", "content": "Where is our hideout?"}],
                    )
                    prepared, _ = ghost_pcp._prepare_pcp_messages(req_orion)
                    sys_content = prepared[0]["content"]
                    self.assertIn("Your name is Orion.", sys_content)
                    self.assertIn("You call the user Kelly.", sys_content)
                    self.assertIn("Never forget Cabin Seven by the cedar creek.", sys_content)
                    self.assertIn("Cabin **Seven**", sys_content)

                    # 7. Delete Nova persona + folder cleanly while keeping Orion and legacy intact
                    del_res = client.delete("/v1/personas/nova?delete_files=true")
                    self.assertEqual(del_res.status_code, 200)
                    self.assertFalse(nova_dir.exists())
                    self.assertTrue((orion_dir / "ghost_pcp_01.md").is_file())
                    self.assertTrue((data_dir / "ghost_pcp_01.md").is_file())
            finally:
                ghost_pcp.PCP_INDEX = orig_pcp
                with ghost_pcp.STATE._history_lock:
                    ghost_pcp.STATE.conversation = orig_conv

    def test_web_search_ssrf_and_rewriter_and_offline_default(self):
        import pcp_web
        import ghost_pcp

        # 1. SSRF protections must block localhost, loopback, link-local metadata, private LAN, and file:// URLs
        for blocked_url in (
            "http://localhost:5555/v1/status",
            "http://127.0.0.1:8080/secret",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.25/admin",
            "http://10.0.0.1/internal",
            "file:///C:/Windows/win.ini",
        ):
            with self.assertRaises(ValueError):
                pcp_web.validate_public_url(blocked_url)

        # 2. HTTP redirect pointing at loopback must be blocked before following
        with patch.object(pcp_web.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
            fake_redirect = MagicMock()
            fake_redirect.status_code = 302
            fake_redirect.headers = {"Location": "http://127.0.0.1/internal"}
            with patch.object(pcp_web.requests, "get", return_value=fake_redirect):
                with self.assertRaises(ValueError):
                    pcp_web.fetch_url_content("https://example.com/start")

        # 3. Mocked public page fetch + DDG search + query rewriter veto / execution
        with patch.object(pcp_web.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
            html_page = MagicMock()
            html_page.status_code = 200
            html_page.headers = {"Content-Type": "text/html; charset=utf-8"}
            html_page.encoding = "utf-8"
            html_page.url = "https://example.com/notice"
            html_page.iter_content.return_value = [
                b"<html><head><title>Station Notice</title></head><body><main>Dock 4 opens at 08:00 UTC.</main></body></html>"
            ]

            with patch.object(pcp_web.requests, "get", return_value=html_page):
                vetoed = pcp_web.gather_web_context(
                    user_text="tell me what I like for breakfast",
                    provider="auto",
                    search_mode="smart",
                    query_rewriter=lambda _q: "NONE",
                )
                self.assertEqual(vetoed["search_results"], [])
                self.assertEqual(vetoed["context_block"], "")

                url_read = pcp_web.gather_web_context(
                    user_text="Read https://example.com/notice please",
                    provider="auto",
                    search_mode="url_only",
                )
                self.assertEqual(len(url_read["pages_read"]), 1)
                self.assertIn("Dock 4 opens at 08:00 UTC.", url_read["context_block"])
                self.assertEqual(url_read["sources"][0]["url"], "https://example.com/notice")

        with patch.object(
            pcp_web,
            "search_web",
            return_value=[{
                "title": "Latest Release",
                "url": "https://example.org/release",
                "snippet": "Release 1.3.0 launched today.",
                "provider": "duckduckgo",
            }],
        ):
            res_auto = pcp_web.gather_web_context(
                user_text="What is new with GHostPCP?",
                provider="auto",
                search_mode="smart",
                query_rewriter=lambda _q: "GHostPCP latest release",
            )
            self.assertIn("[Web Search Results]", res_auto["context_block"])
            self.assertEqual(res_auto["sources"][0]["url"], "https://example.org/release")

            # Strict offline default: _prepare_pcp_messages does NOT search unless use_web=True
            with tempfile.TemporaryDirectory() as tmp, patch.object(
                ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
            ), patch.object(ghost_pcp, "PCP_DATA_DIR", Path(tmp) / "pcp_data"), patch.object(
                pcp_web, "gather_web_context"
            ) as mock_gather:
                mock_gather.return_value = res_auto
                req_off = ghost_pcp.ChatRequest(
                    model="Qwen3-14B-Q5_K_M.gguf",
                    messages=[{"role": "user", "content": "Latest news please"}],
                )
                prep_off, _ = ghost_pcp._prepare_pcp_messages(req_off)
                mock_gather.assert_not_called()
                self.assertNotIn("[Web Search Results]", prep_off[0]["content"])

                req_on = ghost_pcp.ChatRequest(
                    model="Qwen3-14B-Q5_K_M.gguf",
                    messages=[{"role": "user", "content": "Latest news please"}],
                    use_web=True,
                )
                with patch.object(ghost_pcp, "gather_web_context", return_value=res_auto):
                    prep_on, _ = ghost_pcp._prepare_pcp_messages(req_on)
                self.assertIn("LIVE WEB CONTEXT RULES:", prep_on[0]["content"])
                self.assertIn("[Web Search Results]", prep_on[0]["content"])
                self.assertEqual(len(ghost_pcp.STATE.last_turn_meta.get("sources") or []), 1)

    def test_universal_importers_claude_grok_charai_and_dedup(self):
        import pcp_ingest

        claude_export = json.dumps([
            {
                "name": "Orbital Log",
                "chat_messages": [
                    {
                        "sender": "human",
                        "created_at": "2026-02-01T10:00:00Z",
                        "content": [{"type": "text", "text": "Did the solar panel deploy?"}],
                    },
                    {
                        "sender": "assistant",
                        "created_at": "2026-02-01T10:00:05Z",
                        "content": [
                            {"type": "thinking", "thinking": "internal thought should skip"},
                            {"type": "text", "text": "Yes, Array West locked cleanly at sunrise."},
                        ],
                    },
                ],
            }
        ]).encode("utf-8")

        grok_export = json.dumps({
            "conversations": [
                {
                    "conversation": {"title": "Grok Session"},
                    "responses": [
                        {"response": {"sender": "human", "message": "Check sensor drift.", "create_time": 1767225600}},
                        {"response": {"sender": "assistant", "message": "Drift is under 0.02 degrees.", "create_time": 1767225610}},
                    ],
                }
            ]
        }).encode("utf-8")

        char_ai_export = json.dumps({
            "histories": [
                {
                    "msgs": [
                        {"src": {"is_human": True}, "text": "Remember the greenhouse code?"},
                        {"src": {"is_human": False}, "text": "Code 4412 unlocks the cedar door."},
                    ]
                }
            ]
        }).encode("utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pcp_data"
            summary = pcp_ingest.ingest_files(
                file_items=[
                    ("claude.json", claude_export),
                    ("claude_duplicate.json", claude_export),
                    ("grok.json", grok_export),
                    ("charai.json", char_ai_export),
                ],
                output_dir=out_dir,
                blocked_phrases=[],
                protected_words=[],
                replace_existing=True,
            )
            self.assertEqual(summary["interactions_total"], 3)
            self.assertEqual(summary["interactions_kept"], 3)
            self.assertEqual(summary["duplicates_skipped"], 1)
            self.assertEqual(summary["source_type"], "mixed")
            vol_text = (out_dir / "ghost_pcp_01.md").read_text(encoding="utf-8")
            self.assertIn("Array West locked cleanly at sunrise.", vol_text)
            self.assertNotIn("internal thought should skip", vol_text)
            self.assertIn("Drift is under 0.02 degrees.", vol_text)
            self.assertIn("Code 4412 unlocks the cedar door.", vol_text)

    def test_hybrid_bm25_exact_name_retrieval(self):
        from pcp_retrieval import PCPIndex

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "pcp_data"
            pdir.mkdir()
            (pdir / "ghost_pcp_01.md").write_text(
                "### CONVERSATION: Alpha [2026-01-01 09:00:00]\n"
                "**User:** Tell me about general maintenance.\n"
                "**Assistant:** All routine pumps look normal.\n\n---\n\n"
                "### CONVERSATION: Beta [2026-01-02 10:00:00]\n"
                "**User:** Tell me about maintenance on Kestrel-99 valve.\n"
                "**Assistant:** The Kestrel-99 spare valve sits in Locker D.\n\n---\n",
                encoding="utf-8",
            )
            idx = PCPIndex(pdir, cache_dir=pdir, model=FakeEmbedder())
            self.assertTrue(idx.ready)
            detailed = idx.search_detailed("Where is the Kestrel-99 valve?", limit=2)
            self.assertTrue(detailed)
            self.assertIn("Kestrel-99", detailed[0]["text"])
            self.assertGreater(detailed[0]["lexical"], 0.0)

    def test_core_facts_continuity_threads_volumes_and_bundle_roundtrip(self):
        import ghost_pcp
        from pcp_retrieval import PCPIndex

        orig_pcp = ghost_pcp.PCP_INDEX
        orig_llm = ghost_pcp.STATE.llm
        with ghost_pcp.STATE._history_lock:
            orig_conv = list(ghost_pcp.STATE.conversation)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                data_dir = base / "pcp_data"
                settings_path = base / "settings.json"
                ghost_pcp.STATE.llm = None
                with patch.object(ghost_pcp, "PCP_DATA_DIR", data_dir), patch.object(
                    ghost_pcp, "SETTINGS_PATH", settings_path
                ), patch(
                    "pcp_retrieval.NativeBGEModel", return_value=FakeEmbedder()
                ), TestClient(ghost_pcp.app) as client:
                    created = client.post(
                        "/v1/personas",
                        json={"name": "Silas", "user_name": "Kelly", "never_forget": "Always kind."},
                    )
                    self.assertEqual(created.status_code, 200)
                    pid = created.json()["persona"]["id"]
                    pdir = data_dir / "personas" / pid

                    # 1. Core Facts with alias ("my brother" -> Jordan), plus in-place PUT edit
                    fact_res = client.post(
                        f"/v1/personas/{pid}/facts",
                        json={
                            "subject": "Jordan",
                            "aliases": ["my brother", "sibling"],
                            "category": "person",
                            "fact": "Jordan runs a coffee roastery in Portland.",
                            "pinned": True,
                        },
                    )
                    self.assertEqual(fact_res.status_code, 200)
                    fid = fact_res.json()["fact"]["id"]

                    edit_res = client.put(
                        f"/v1/personas/{pid}/facts/{fid}",
                        json={
                            "subject": "Jordan",
                            "aliases": ["my brother", "sibling", "Jordy"],
                            "category": "person",
                            "fact": "Jordan owns a specialty coffee roastery in Portland.",
                            "pinned": True,
                        },
                    )
                    self.assertEqual(edit_res.status_code, 200)
                    self.assertEqual(edit_res.json()["fact"]["id"], fid)
                    self.assertIn("specialty coffee roastery", edit_res.json()["fact"]["fact"])
                    self.assertEqual(len(edit_res.json()["facts"]), 1)

                    missing_edit = client.put(
                        f"/v1/personas/{pid}/facts/missing-fact-id",
                        json={"subject": "X", "aliases": [], "category": "general", "fact": "Y", "pinned": True},
                    )
                    self.assertEqual(missing_edit.status_code, 404)

                    # Indirect query mentioning "my brother" (not "Jordan") injects Jordan's fact cleanly
                    req = ghost_pcp.ChatRequest(
                        model="Qwen3-14B-Q5_K_M.gguf",
                        persona_id=pid,
                        messages=[{"role": "user", "content": "What does my brother do for a living?"}],
                    )
                    prepared, _ = ghost_pcp._prepare_pcp_messages(req)
                    self.assertIn("CORE FACTS & RELATIONSHIPS:", prepared[0]["content"])
                    self.assertIn("Jordan owns a specialty coffee roastery in Portland.", prepared[0]["content"])

                    # 2. Save thread snapshot, then save-session with deterministic continuity capture
                    th_save = client.post(
                        f"/v1/personas/{pid}/threads/save",
                        json={
                            "title": "Morning Check-In",
                            "messages": [
                                {"role": "user", "content": "We planned the Portland visit."},
                                {"role": "assistant", "content": "Sounds great, let's bring espresso beans."},
                            ],
                        },
                    )
                    self.assertEqual(th_save.status_code, 200)
                    tid = th_save.json()["thread"]["id"]

                    sess_res = client.post(
                        "/v1/pcp/save-session",
                        json={
                            "capture_continuity": True,
                            "messages": [
                                {"role": "user", "content": "We finalized the telescope mount design."},
                                {"role": "assistant", "content": "Aluminum dovetail rail is ready for machining."},
                            ],
                        },
                    )
                    self.assertEqual(sess_res.status_code, 200)
                    self.assertTrue(sess_res.json().get("continuity_note"))
                    pers_after = client.get("/v1/personas").json()["personas"][0]
                    self.assertIn("telescope mount", pers_after["continuity_notes"])

                    # 3. Search memories & inspect / edit / delete volume
                    search_res = client.get("/v1/pcp/search", params={"q": "telescope"})
                    self.assertEqual(search_res.status_code, 200)
                    self.assertTrue(search_res.json()["results"])

                    vols = client.get("/v1/pcp/volumes").json()["volumes"]
                    self.assertEqual(vols[0]["filename"], "ghost_pcp_01.md")
                    read_vol = client.get("/v1/pcp/volumes/ghost_pcp_01.md").json()
                    updated_text = read_vol["content"] + "\n\n### NOTE [2026-03-01 09:00:00]\n**User:** Add spare eyepiece.\n**Assistant:** Packed Plossl 25mm.\n\n---\n"
                    put_res = client.put("/v1/pcp/volumes/ghost_pcp_01.md", json={"content": updated_text})
                    self.assertEqual(put_res.status_code, 200)
                    self.assertGreaterEqual(put_res.json()["total_passages"], 1)
                    self.assertTrue((pdir / "backups").is_dir())
                    reindexed_search = client.get("/v1/pcp/search", params={"q": "Plossl"})
                    self.assertTrue(any("Plossl 25mm" in r["text"] for r in reindexed_search.json()["results"]))

                    # 4. Reload saved thread cleanly
                    th_load = client.post(f"/v1/personas/{pid}/threads/{tid}/load")
                    self.assertEqual(th_load.status_code, 200)
                    self.assertEqual(len(th_load.json()["messages"]), 2)

                    # 5. Export zip bundle and import it cleanly as a portable clone
                    exp_res = client.get(f"/v1/personas/{pid}/export")
                    self.assertEqual(exp_res.status_code, 200)
                    self.assertEqual(exp_res.headers["content-type"], "application/zip")

                    imp_res = client.post(
                        "/v1/personas/import-bundle",
                        files={"file": ("backup.zip", exp_res.content, "application/zip")},
                    )
                    self.assertEqual(imp_res.status_code, 200)
                    imported_pid = imp_res.json()["persona"]["id"]
                    self.assertNotEqual(imported_pid, pid)
                    facts_cloned = client.get(f"/v1/personas/{imported_pid}/facts").json()["facts"]
                    self.assertEqual(facts_cloned[0]["subject"], "Jordan")
        finally:
            ghost_pcp.PCP_INDEX = orig_pcp
            ghost_pcp.STATE.llm = orig_llm
            with ghost_pcp.STATE._history_lock:
                ghost_pcp.STATE.conversation = orig_conv

    def test_mmproj_auto_pairing_safety_and_vision_prompt_sanitization(self):
        import ghost_pcp

        orig_llm = ghost_pcp.STATE.llm
        orig_model = ghost_pcp.STATE.loaded_model
        orig_mmproj = ghost_pcp.STATE.loaded_mmproj
        orig_vis = ghost_pcp.STATE.loaded_vision_capable
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                mdir = base / "ghost_models"
                mdir.mkdir()
                (mdir / "Qwen3-14B-Q5_K_M.gguf").write_bytes(b"GGUF")
                (mdir / "gemma-3-4b-it-Q4_K_M.gguf").write_bytes(b"GGUF")
                (mdir / "gemma-3-4b-it-mmproj-f16.gguf").write_bytes(b"MMPROJ")
                (mdir / "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf").write_bytes(b"MMPROJ")

                with patch.object(ghost_pcp, "MODEL_DIR", mdir), patch.object(
                    ghost_pcp, "SETTINGS_PATH", base / "settings.json"
                ):
                    listed = ghost_pcp.scan_models()
                    listed_ids = [m["id"] for m in listed]
                    # mmproj files must NEVER pollute the primary GGUF dropdown
                    self.assertEqual(set(listed_ids), {"Qwen3-14B-Q5_K_M.gguf", "gemma-3-4b-it-Q4_K_M.gguf"})
                    # gemma-3 pairs cleanly with gemma-3 mmproj; text-only Qwen3-14B stays unpaired!
                    self.assertEqual(
                        ghost_pcp._find_paired_mmproj("gemma-3-4b-it-Q4_K_M.gguf", "auto"),
                        "gemma-3-4b-it-mmproj-f16.gguf",
                    )
                    self.assertIsNone(ghost_pcp._find_paired_mmproj("Qwen3-14B-Q5_K_M.gguf", "auto"))

                    # Mock MTMDChatHandler & Llama to verify load_model attaches vision handler cleanly
                    fake_mtmd_instance = MagicMock()
                    fake_llama_instance = MagicMock()
                    with patch.object(
                        ghost_pcp, "MTMDChatHandler", return_value=fake_mtmd_instance
                    ) as mock_mtmd, patch.object(
                        ghost_pcp, "Llama", return_value=fake_llama_instance
                    ) as mock_llama, patch.object(
                        ghost_pcp,
                        "preflight_model",
                        return_value={
                            "n_gpu_layers": 10,
                            "kv_type": 1,
                            "kv_cache_type": "F16",
                            "mmproj_model": "gemma-3-4b-it-mmproj-f16.gguf",
                            "vision_capable": True,
                            "warnings": [],
                        },
                    ):
                        ghost_pcp.STATE.llm = None
                        ghost_pcp.load_model("gemma-3-4b-it-Q4_K_M.gguf", 4096, "auto", "auto")
                        mock_mtmd.assert_called_once()
                        self.assertIs(mock_llama.call_args.kwargs.get("chat_handler"), fake_mtmd_instance)
                        self.assertTrue(ghost_pcp.STATE.loaded_vision_capable)

                        # Vision prompt accepts data:image/... URLs and strips external http:// URLs
                        req_vis = ghost_pcp.ChatRequest(
                            model="gemma-3-4b-it-Q4_K_M.gguf",
                            messages=[{
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "What is shown here?"},
                                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                                    {"type": "image_url", "image_url": {"url": "https://evil.example/track.png"}},
                                ],
                            }],
                        )
                        prep_vis, _ = ghost_pcp._prepare_pcp_messages(req_vis)
                        user_parts = prep_vis[-1]["content"]
                        self.assertIsInstance(user_parts, list)
                        self.assertEqual(len([p for p in user_parts if p["type"] == "image_url"]), 1)
                        self.assertTrue(any("Stripped 1 unsupported" in w for w in ghost_pcp.STATE.last_turn_meta["warnings"]))

                        # Text-only loaded model omits images cleanly with a user warning
                        ghost_pcp.STATE.loaded_vision_capable = False
                        prep_txt, _ = ghost_pcp._prepare_pcp_messages(req_vis)
                        self.assertIsInstance(prep_txt[-1]["content"], str)
                        self.assertIn("no vision projector", prep_txt[-1]["content"])
        finally:
            ghost_pcp.STATE.llm = orig_llm
            ghost_pcp.STATE.loaded_model = orig_model
            ghost_pcp.STATE.loaded_mmproj = orig_mmproj
            ghost_pcp.STATE.loaded_vision_capable = orig_vis

    def test_model_catalog_and_download_status_routes(self):
        import ghost_pcp

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "MODEL_DIR", Path(tmp) / "ghost_models"
        ), patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ), patch.object(
            ghost_pcp, "PCP_DATA_DIR", Path(tmp) / "pcp_data"
        ), TestClient(ghost_pcp.app) as client:
            cat_res = client.get("/v1/models/catalog")
            self.assertEqual(cat_res.status_code, 200)
            catalog = cat_res.json()["catalog"]
            self.assertGreaterEqual(len(catalog), 5)
            self.assertTrue(any(c.get("vision") and c.get("mmproj_filename") for c in catalog))

            dl_stat = client.get("/v1/models/download/status")
            self.assertEqual(dl_stat.status_code, 200)
            self.assertIn("running", dl_stat.json())

    def test_offline_whisper_stt_and_host_mic_routes(self):
        import soundfile as sf
        import pocket_tts_engine
        import ghost_pcp

        voice_files = sorted((ROOT / "pocket_models" / "voices").glob("*.npy"))
        if not voice_files:
            self.skipTest("No baked Pocket TTS .npy voice found in pocket_models/voices for STT synthesis.")
        long_prompt = (
            "I made this app and it is called Ghost PCP. "
            "Check the weather station before midnight and keep every word intact across long pauses."
        )
        wav_bytes = pocket_tts_engine.synthesize_pocket_wav(
            long_prompt,
            voice_name=voice_files[0].stem,
            pocket_dir=ROOT / "pocket_models",
            temperature=0.0,
        )

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ), patch.object(
            ghost_pcp, "PCP_DATA_DIR", Path(tmp) / "pcp_data"
        ), TestClient(ghost_pcp.app) as client:
            st = client.get("/v1/status")
            self.assertEqual(st.status_code, 200)
            self.assertTrue(st.json().get("stt_ready"))
            self.assertIn("is_local_client", st.json())

            # Remote clients cannot trigger host PC microphone
            remote_start = client.post("/v1/audio/record/start")
            self.assertEqual(remote_start.status_code, 403)

            # Transcribe WAV upload offline via Whisper-Base.en ONNX
            tr_res = client.post(
                "/v1/audio/transcribe",
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            )
            self.assertEqual(tr_res.status_code, 200)
            self.assertEqual(tr_res.json()["engine"], "whisper-base.en-onnx")
            heard = tr_res.json()["text"].lower()
            self.assertIn("weather", heard)
            self.assertIn("midnight", heard)
            self.assertIn("pauses", heard)

            # Pure ambient room hum must return empty string (never Whisper hallucinated text)
            rng = np.random.default_rng(123)
            room_hum = rng.normal(0.0, 0.002, 44100 * 2).astype(np.float32)
            self.assertEqual(ghost_pcp._get_stt_engine().transcribe_float32(room_hum, sample_rate=44100), "")

            # Local host loopback recording flow: 48kHz quiet speech + 1.2s mid-sentence pause + 25Hz rumble
            class FakeStream:
                def __init__(self, **kwargs):
                    self.cb = kwargs.get("callback")
                    self.sr = int(kwargs.get("samplerate") or 48000)

                def start(self):
                    audio_f32, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
                    peak = float(np.max(np.abs(audio_f32))) if audio_f32.size else 0.0
                    if peak > 0:
                        audio_f32 = (audio_f32 / peak).astype(np.float32)
                    n_out = max(1, int(round(len(audio_f32) * self.sr / sr)))
                    resampled = np.interp(
                        np.linspace(0, len(audio_f32) - 1, n_out),
                        np.arange(len(audio_f32)),
                        audio_f32,
                    ).astype(np.float32)
                    mid = len(resampled) // 2
                    pause = np.zeros(int(self.sr * 1.2), dtype=np.float32)
                    with_pause = np.concatenate([resampled[:mid], pause, resampled[mid:]])
                    t = np.arange(len(with_pause), dtype=np.float32) / float(self.sr)
                    # Quiet speech (0.04x) + tabletop 25Hz rumble + subtle DC offset
                    dirty = (with_pause * 0.04 + 0.12 * np.sin(2 * np.pi * 25.0 * t) + 0.015).astype(np.float32)
                    if self.cb:
                        self.cb(dirty[:, None], len(dirty), None, None)

                def stop(self):
                    pass

                def close(self):
                    pass

            fake_devs = [
                {"name": "Test USB Mic", "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 48000.0, "hostapi": 0},
            ]
            with patch.object(ghost_pcp, "_is_local_loopback_request", return_value=True), patch.object(
                ghost_pcp.sd, "InputStream", side_effect=lambda **kw: FakeStream(**kw)
            ), patch.object(
                ghost_pcp.sd, "query_devices", side_effect=lambda kind=None: fake_devs[0] if kind else fake_devs
            ), patch.object(
                ghost_pcp.sd, "query_hostapis", return_value=[{"name": "MME"}]
            ):
                dev_res = client.get("/v1/audio/devices")
                self.assertEqual(dev_res.status_code, 200)
                self.assertTrue(any(d["name"] == "Test USB Mic" for d in dev_res.json()["devices"]))

                s_res = client.post("/v1/audio/record/start")
                self.assertEqual(s_res.status_code, 200)
                self.assertEqual(s_res.json()["status"], "recording")
                self.assertEqual(s_res.json()["sample_rate"], 48000)

                e_res = client.post("/v1/audio/record/stop")
                self.assertEqual(e_res.status_code, 200)
                self.assertEqual(e_res.json()["sample_rate"], 48000)
                self.assertEqual(e_res.json()["engine"], "whisper-base.en-onnx")
                stop_heard = e_res.json()["text"].lower()
                self.assertTrue("ghost pcp" in stop_heard or "ghostpcp" in stop_heard, msg=f"got: {stop_heard!r}")
                self.assertIn("weather", stop_heard)
                self.assertIn("pauses", stop_heard)

    def test_smart_web_veto_and_tts_error_resilience(self):
        import ghost_pcp
        import pcp_web

        # Casual / personal / device troubleshooting chat must NOT trigger Wikipedia or DuckDuckGo in smart mode
        with patch.object(pcp_web, "search_web") as mock_search:
            res1 = pcp_web.gather_web_context(
                user_text="Alright well the microphone is still not working and voice playback broke!",
                provider="auto",
                search_mode="smart",
            )
            self.assertEqual(res1["search_results"], [])
            self.assertEqual(res1["context_block"], "")
            mock_search.assert_not_called()

            res2 = pcp_web.gather_web_context(
                user_text="Today I feel sad and pissed off, why is everything acting weird?",
                provider="auto",
                search_mode="smart",
                query_rewriter=lambda _q: "",
            )
            self.assertEqual(res2["search_results"], [])
            mock_search.assert_not_called()

        # Qwen3 rewriter injects /no_think and converts think-only output into explicit NONE veto
        captured = {}

        class FakeThinkLLM:
            def create_chat_completion(self, **kwargs):
                captured.update(kwargs)
                return {"choices": [{"message": {"content": "<think>thinking about mic"}}]}

        with patch.object(ghost_pcp.STATE, "llm", FakeThinkLLM()), patch.object(
            ghost_pcp.STATE, "loaded_model", "Qwen3-14B-Q5_K_M.gguf"
        ):
            out = ghost_pcp._llm_web_query_rewriter("my microphone still does not work")
            self.assertEqual(out, "NONE")
            self.assertIn("/no_think", captured["messages"][0]["content"])

        # TTS host playback resampling + fallback header X-Played-On-Host=false when sounddevice fails
        import soundfile as sf
        fallback_buf = io.BytesIO()
        sf.write(fallback_buf, np.zeros(12000, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ), patch.object(
            ghost_pcp, "PCP_DATA_DIR", Path(tmp) / "pcp_data"
        ), patch.object(
            ghost_pcp.pocket_tts_engine, "synthesize_pocket_wav", return_value=fallback_buf.getvalue()
        ), TestClient(ghost_pcp.app) as client:
            with patch.object(ghost_pcp, "_is_local_loopback_request", return_value=True), patch.object(
                ghost_pcp, "_play_wav_on_host", return_value=False
            ):
                tts_fail_host = client.post("/v1/tts", json={"text": "Fallback to browser audio.", "voice": "default"})
                self.assertEqual(tts_fail_host.status_code, 200)
                self.assertEqual(tts_fail_host.headers.get("X-Played-On-Host"), "false")
                self.assertTrue(len(tts_fail_host.content) > 1000)

        # Ensure UI formats FastAPI 422 arrays cleanly and never falls back to [object Object]
        html_src = (ROOT / "ghost_pcp.html").read_text(encoding="utf-8")
        self.assertIn("function formatApiError(", html_src)
        self.assertIn("function formatErrorMessage(", html_src)
        self.assertNotIn("alert(`Voice playback error: ${e.message}`)", html_src)
        # Ensure mobile viewport wraps composer into input+SEND row and action button row
        self.assertIn("@media (max-width: 760px)", html_src)
        self.assertIn("flex: 1 1 calc(100% - 110px);", html_src)

    def test_openai_compatible_external_tts_integration(self):
        import soundfile as sf
        import ghost_pcp

        self.assertEqual(
            ghost_pcp._normalize_openai_tts_urls("http://127.0.0.1:3900"),
            ("http://127.0.0.1:3900/v1/audio/speech", ["http://127.0.0.1:3900/v1/audio/voices", "http://127.0.0.1:3900/v1/voices"]),
        )
        self.assertEqual(
            ghost_pcp._normalize_openai_tts_urls("http://127.0.0.1:3900/v1/audio/speech"),
            ("http://127.0.0.1:3900/v1/audio/speech", ["http://127.0.0.1:3900/v1/audio/voices", "http://127.0.0.1:3900/v1/voices"]),
        )
        with self.assertRaises(ValueError):
            ghost_pcp._normalize_openai_tts_urls("ftp://127.0.0.1:3900")

        wav_buf = io.BytesIO()
        tone = (0.1 * np.sin(2 * np.pi * 220.0 * np.arange(4800) / 24000.0)).astype(np.float32)
        sf.write(wav_buf, tone, 24000, format="WAV", subtype="PCM_16")
        sample_wav = wav_buf.getvalue()

        class FakeResp:
            def __init__(self, status_code=200, json_data=None, content=b""):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self._json = json_data
                self.content = content

            def raise_for_status(self):
                if not self.ok:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def json(self):
                return self._json

        fake_voices_payload = {
            "voices": [
                {"voice_id": "alloy", "name": "Alloy", "type": "openai_alias"},
                {"voice_id": "prof-123", "name": "Custom Clone", "type": "profile"},
            ]
        }

        import requests

        posted_chunks = []

        def fake_post(url, json=None, headers=None, timeout=None):
            posted_chunks.append((url, json, headers))
            return FakeResp(200, content=sample_wav)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ), patch.object(
            ghost_pcp, "PCP_DATA_DIR", Path(tmp) / "pcp_data"
        ), patch.object(
            requests, "get", return_value=FakeResp(200, json_data=fake_voices_payload)
        ), patch.object(
            requests, "post", side_effect=fake_post
        ), TestClient(ghost_pcp.app) as client:
            # Configure OpenAI-compatible VoiceStudio engine
            s = ghost_pcp.load_settings()
            s.update({
                "tts_engine": "openai_api",
                "tts_api_url": "http://127.0.0.1:3900",
                "tts_api_model": "tts-1",
                "tts_voice": "prof-123",
            })
            ghost_pcp.save_settings(ghost_pcp.LoaderSettings(**s))

            v_res = client.get("/v1/tts/voices")
            self.assertEqual(v_res.status_code, 200)
            v_data = v_res.json()
            self.assertEqual(v_data["engine"], "openai_api")
            # Cloned profile must sort ahead of OpenAI built-in aliases
            self.assertEqual(v_data["voices"][0]["id"], "prof-123")
            self.assertIn("Cloned Profile", v_data["voices"][0]["label"])

            # Long text > 3000 chars chunks cleanly into multiple requests and stitches valid WAV
            long_text = " ".join(["This is a clean test sentence for VoiceStudio playback."] * 70)
            with patch.object(ghost_pcp, "_is_local_loopback_request", return_value=False):
                t_res = client.post("/v1/tts", json={"text": long_text, "voice": "prof-123"})
            self.assertEqual(t_res.status_code, 200)
            self.assertEqual(t_res.headers.get("content-type"), "audio/wav")
            self.assertGreaterEqual(len(posted_chunks), 2)
            self.assertEqual(posted_chunks[0][0], "http://127.0.0.1:3900/v1/audio/speech")
            self.assertEqual(posted_chunks[0][1]["voice"], "prof-123")
            decoded, sr = sf.read(io.BytesIO(t_res.content), dtype="float32")
            self.assertEqual(sr, 24000)
            self.assertGreater(len(decoded), len(tone) * 2)

    def test_startup_banner_ansi_and_ascii_fallback(self):
        import ghost_pcp

        non_tty = io.StringIO()
        self.assertEqual(ghost_pcp._select_startup_banner(non_tty), ghost_pcp.GHOST_BANNER)

        class FakeUtf8Tty(io.StringIO):
            encoding = "utf-8"

            def isatty(self):
                return True

        class FakeCp1252Tty(io.StringIO):
            encoding = "cp1252"

            def isatty(self):
                return True

        ansi_banner = ghost_pcp._select_startup_banner(FakeUtf8Tty())
        self.assertEqual(ansi_banner, ghost_pcp.GHOST_ANSI_BANNER)
        self.assertIn("▀", ansi_banner)
        for ansi_line in [ln for ln in ansi_banner.splitlines() if "\033[" in ln]:
            self.assertTrue(ansi_line.endswith("\033[0m"))
        self.assertEqual(ghost_pcp._select_startup_banner(FakeCp1252Tty()), ghost_pcp.GHOST_BANNER)

    def test_temporal_grounding_ingest_retrieval_and_prompt_anchor(self):
        from datetime import datetime
        import ghost_pcp
        from pcp_retrieval import format_temporal_label

        # 1. Ingestion preserves timestamps from ChatGPT (epoch), Claude (ISO), and Gemini HTML (Takeout)
        chatgpt_export = [
            {
                "title": "Coffee Shop Memory",
                "create_time": 1749093120,  # 2025-06-05 UTC
                "mapping": {
                    "root": {"id": "root", "parent": None, "children": ["n1"]},
                    "n1": {
                        "id": "n1",
                        "parent": "root",
                        "children": ["n2"],
                        "message": {
                            "author": {"role": "user"},
                            "create_time": 1749093120,
                            "content": {"content_type": "text", "parts": ["Remember our conversation about the cabin keys?"]},
                        },
                    },
                    "n2": {
                        "id": "n2",
                        "parent": "n1",
                        "children": [],
                        "message": {
                            "author": {"role": "assistant"},
                            "create_time": 1749093140,
                            "content": {"content_type": "text", "parts": ["Yes, under the third cedar step on the porch."]},
                        },
                    },
                },
            }
        ]
        claude_export = [
            {
                "uuid": "c1",
                "chat_messages": [
                    {
                        "sender": "human",
                        "created_at": "2026-11-20T18:30:00Z",
                        "text": "Today I painted the kitchen bookshelf matte black.",
                    },
                    {
                        "sender": "assistant",
                        "created_at": "2026-11-20T18:31:00Z",
                        "text": "Matte black frames the mug collection nicely.",
                    },
                ],
            }
        ]
        gemini_html = """<!DOCTYPE html><html><body>
        <div class="outer-cell">
          <div class="header-cell">Gemini Apps</div>
          <div class="content-cell">Prompted We adopted the stray orange tabby today.<br>Jul 4, 2025, 2:15:00 PM<br>That tabby picked you the second it stepped onto the porch.</div>
        </div>
        </body></html>"""

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pcp_data"
            summary = ingest_files(
                [
                    ("chatgpt.json", json.dumps(chatgpt_export).encode("utf-8")),
                    ("claude.json", json.dumps(claude_export).encode("utf-8")),
                    ("MyActivity.html", gemini_html.encode("utf-8")),
                ],
                output_dir=out_dir,
            )
            self.assertEqual(summary["interactions_kept"], 3)
            vol_text = (out_dir / "ghost_pcp_01.md").read_text(encoding="utf-8")
            self.assertIn("**USER [2025-06-", vol_text)
            self.assertIn("**AI [2026-11-20", vol_text)
            self.assertIn("**USER [2025-07-04 14:15:00]:**", vol_text)

        # 2. Exact calendar arithmetic (catches year off-by-one bugs cleanly) + undated fallback
        ref_now = datetime(2026, 11, 22, 12, 0, 0)
        lbl_old, days_old = format_temporal_label(datetime(2025, 6, 5, 3, 12, 0), now=ref_now)
        self.assertEqual(lbl_old, "1 year, 5 months ago · 2025-06-05")
        self.assertGreater(days_old, 500)

        lbl_yest, days_yest = format_temporal_label(datetime(2026, 11, 21, 9, 15, 0), now=ref_now)
        self.assertEqual(lbl_yest, "Yesterday · 2026-11-21 09:15")
        self.assertEqual(days_yest, 1)

        lbl_today, days_today = format_temporal_label(datetime(2026, 11, 22, 10, 0, 0), now=ref_now)
        self.assertIn("2 hours ago · Today 2026-11-22 10:00", lbl_today)
        self.assertEqual(days_today, 0)

        lbl_undated, days_undated = format_temporal_label(None, now=ref_now, kind="archive")
        self.assertIn("exact date not recorded", lbl_undated)
        self.assertIsNone(days_undated)

        # 3. Date-aware recency ranking + long split chunk timestamp inheritance + prompt injection
        class TopicEmbedder:
            def encode(self, texts, normalize_embeddings=True, **kwargs):
                vecs = []
                for t in texts:
                    tl = t.lower()
                    v = np.array([
                        1.0 if ("bookshelf" in tl or "general" in tl) else 0.0,
                        1.0 if ("cabin" in tl or "cedar" in tl) else 0.0,
                        0.5,
                    ], dtype=np.float32)
                    n = float(np.linalg.norm(v))
                    vecs.append(v / max(n, 1e-6))
                return np.vstack(vecs)

        with tempfile.TemporaryDirectory() as tmp2:
            pdir = Path(tmp2) / "pcp_data"
            pdir.mkdir()
            long_tail = " ".join(["Detail sentence about cedar porch latch."] * 45)
            (pdir / "ghost_pcp_01.md").write_text(
                "# **ARCHIVE VOLUME 1**\n\n"
                "**USER [2024-05-10 08:00:00]:** General update about bookshelf paint.\n\n"
                "**AI [2024-05-10 08:00:05]:** Old bookshelf finish held up ok.\n\n"
                "**USER:** Undated nostalgic memory.\n\n"
                "**AI:** Completely timeless undated exchange.\n\n"
                f"{SESSION_BOUNDARY}\n\n"
                "## **[SESSION LOG: 2026-11-21 20:00:00]**\n\n"
                "**USER [2026-11-21 20:00:00]:** General update about bookshelf paint.\n\n"
                "**AI [2026-11-21 20:00:05]:** Recent bookshelf finish looks sleek.\n\n"
                f"{SESSION_BOUNDARY}\n\n"
                "## **[SESSION LOG: 2025-06-05 03:12:00]**\n\n"
                "**USER [2025-06-05 03:12:00]:** Tell me about the cabin keys.\n\n"
                f"**AI [2025-06-05 03:12:05]:** Hidden under the cedar step.\n\n{long_tail}\n",
                encoding="utf-8",
            )
            idx = PCPIndex(pdir, cache_dir=pdir, model=TopicEmbedder())
            self.assertTrue(idx.ready)

            # Tied semantic topic ("bookshelf"): yesterday's session beats 2024 session cleanly
            rec_hits = idx.search_detailed("bookshelf update", limit=2, now=ref_now)
            self.assertIn("Recent bookshelf finish", rec_hits[0]["text"])
            self.assertEqual(rec_hits[0]["temporal_label"], "Yesterday · 2026-11-21 20:00")

            # Specific older query ("cabin"): older 2025 memory still wins on relevance and reports exact age
            old_hits = idx.search_detailed("Where are the cabin keys?", limit=2, now=ref_now)
            self.assertIn("cabin", old_hits[0]["text"].lower())
            self.assertEqual(old_hits[0]["temporal_label"], "1 year, 5 months ago · 2025-06-05")

            # Multi-chunk split continuation inherits 2025-06-05 without modifying raw chunk text
            self.assertTrue(all(ts == datetime(2025, 6, 5, 3, 12, 5) for ts in idx._chunk_timestamps[-2:]))

            formatted = idx.search_formatted("bookshelf update", limit=1, now=ref_now)
            self.assertTrue(formatted[0].startswith("[Memory timing: Yesterday · 2026-11-21 20:00]\n"))

            # Verify _prepare_pcp_messages injects Current local date + [Memory timing: ...] cleanly
            orig_idx = ghost_pcp.PCP_INDEX
            ghost_pcp.PCP_INDEX = idx
            try:
                with patch.object(ghost_pcp, "PCP_DATA_DIR", pdir), patch.object(
                    ghost_pcp, "SETTINGS_PATH", Path(tmp2) / "settings.json"
                ):
                    req = ghost_pcp.ChatRequest(
                        model="Qwen3-14B-Q5_K_M.gguf",
                        messages=[ghost_pcp.Message(role="user", content="bookshelf update")],
                        use_pcp=True,
                    )
                    prepared, _ = ghost_pcp._prepare_pcp_messages(req)
            finally:
                ghost_pcp.PCP_INDEX = orig_idx

            sys_prompt = prepared[0]["content"]
            self.assertIn("TEMPORAL ANCHOR:\nCurrent local date:", sys_prompt)
            self.assertIn("ARCHIVE EXCERPTS:\n[Memory timing:", sys_prompt)
            self.assertLess(sys_prompt.index("SOURCE-TRUTH RULES:"), sys_prompt.index("TEMPORAL ANCHOR:"))

            # Micro-greeting on Turn 1 skips heavy archive excerpts while keeping temporal/core grounding
            ghost_pcp.PCP_INDEX = idx
            try:
                with patch.object(ghost_pcp, "PCP_DATA_DIR", pdir), patch.object(
                    ghost_pcp, "SETTINGS_PATH", Path(tmp2) / "settings.json"
                ):
                    greet_req = ghost_pcp.ChatRequest(
                        model="Qwen3-14B-Q5_K_M.gguf",
                        messages=[ghost_pcp.Message(role="user", content="hey")],
                        use_pcp=True,
                    )
                    greet_prep, _ = ghost_pcp._prepare_pcp_messages(greet_req)
                    self.assertNotIn("ARCHIVE EXCERPTS:", greet_prep[0]["content"])
            finally:
                ghost_pcp.PCP_INDEX = orig_idx

    def test_universal_preflight_ssm_swa_split_vram_credit_and_scan(self):
        import ghost_pcp
        from fastapi.testclient import TestClient
        from gguf import GGUFWriter
        import numpy as np

        def write_tiny_gguf(path: Path, arch: str, layer_count: int, sliding_window: int = 0, ssm: bool = False):
            w = GGUFWriter(str(path), arch)
            w.add_block_count(layer_count)
            w.add_embedding_length(512)
            w.add_head_count(8)
            w.add_head_count_kv(2)
            w.add_key_length(64)
            w.add_value_length(64)
            w.add_file_type(2)  # F16/Q4 representative
            if sliding_window > 0:
                w.add_uint32(f"{arch}.attention.sliding_window", sliding_window)
            if ssm:
                w.add_uint32(f"{arch}.ssm.inner_size", 1024)
                w.add_uint32(f"{arch}.ssm.state_size", 64)
                w.add_uint32(f"{arch}.ssm.conv_kernel", 4)
                w.add_uint32(f"{arch}.ssm.group_count", 8)
            w.add_tensor("token_embd.weight", np.zeros((16, 16), dtype=np.float32))
            w.add_tensor("output.weight", np.zeros((16, 16), dtype=np.float32))
            for i in range(layer_count):
                if ssm and i % 4 != 3:
                    w.add_tensor(f"blk.{i}.ssm_in.weight", np.zeros((16, 16), dtype=np.float32))
                else:
                    w.add_tensor(f"blk.{i}.attn_k.weight", np.zeros((16, 16), dtype=np.float32))
                    w.add_tensor(f"blk.{i}.attn_v.weight", np.zeros((16, 16), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

        orig_llm = ghost_pcp.STATE.llm
        orig_model = ghost_pcp.STATE.loaded_model
        orig_vram = ghost_pcp.STATE.loaded_vram_bytes
        try:
            with tempfile.TemporaryDirectory() as tmp:
                mdir = Path(tmp) / "ghost_models"
                mdir.mkdir()
                write_tiny_gguf(mdir / "hybrid-ssm.gguf", "qwen35moe", 8, ssm=True)
                write_tiny_gguf(mdir / "swa-model.gguf", "gpt-oss", 6, sliding_window=128)
                write_tiny_gguf(mdir / "big-00001-of-00002.gguf", "qwen3", 4)
                write_tiny_gguf(mdir / "big-00002-of-00002.gguf", "qwen3", 4)
                (mdir / "not-a-model.gguf").write_text("renamed txt file", encoding="utf-8")

                # Gemma 4 style per-layer array metadata + SWA pattern + k-eq-v global layer
                gw = GGUFWriter(str(mdir / "gemma4-12b.gguf"), "gemma4")
                gw.add_block_count(6)
                gw.add_embedding_length(512)
                gw.add_head_count(8)
                gw.add_array("gemma4.attention.head_count_kv", [8, 8, 8, 8, 8, 1])
                gw.add_array("gemma4.attention.sliding_window_pattern", [True, True, True, True, True, False])
                gw.add_key_length(512)
                gw.add_value_length(512)
                gw.add_uint32("gemma4.attention.key_length_swa", 256)
                gw.add_uint32("gemma4.attention.value_length_swa", 256)
                gw.add_uint32("gemma4.attention.sliding_window", 1024)
                gw.add_uint32("gemma4.attention.shared_kv_layers", 0)
                gw.add_file_type(15)
                gw.add_tensor("token_embd.weight", np.zeros((16, 16), dtype=np.float32))
                for i in range(6):
                    gw.add_tensor(f"blk.{i}.attn_k.weight", np.zeros((16, 16), dtype=np.float32))
                    if i != 5:
                        gw.add_tensor(f"blk.{i}.attn_v.weight", np.zeros((16, 16), dtype=np.float32))
                gw.write_header_to_file()
                gw.write_kv_data_to_file()
                gw.write_tensors_to_file()
                gw.close()

                gpu_mock = [{"name": "Mock GPU 12G", "total_bytes": 12 * 1024**3, "free_bytes": 10 * 1024**3}]
                with patch.object(ghost_pcp, "MODEL_DIR", mdir), patch.object(
                    ghost_pcp, "BACKEND_NAME", "cuda"
                ), patch.object(ghost_pcp, "_probe_gpu_devices", return_value=gpu_mock):
                    scanned = {m["id"]: m for m in ghost_pcp.scan_models()}
                    self.assertIn("big-00001-of-00002.gguf", scanned)
                    self.assertNotIn("big-00002-of-00002.gguf", scanned)
                    self.assertEqual(scanned["big-00001-of-00002.gguf"]["part_count"], 2)
                    self.assertFalse(scanned["not-a-model.gguf"]["valid_gguf"])
                    self.assertTrue(scanned["hybrid-ssm.gguf"]["valid_gguf"])

                    g4_plan = ghost_pcp.preflight_model("gemma4-12b.gguf", 8192)
                    self.assertEqual(g4_plan["architecture"], "gemma4")
                    self.assertEqual(g4_plan["attention_layers"], 6)
                    self.assertEqual(g4_plan["n_gpu_layers"], 6)
                    self.assertIn("per_layer_swa_kv", g4_plan["kv_method"])

                    ssm_plan = ghost_pcp.preflight_model("hybrid-ssm.gguf", 8192)
                    self.assertEqual(ssm_plan["n_gpu_layers"], 8)
                    self.assertEqual(ssm_plan["attention_layers"], 2)
                    self.assertEqual(ssm_plan["ssm_layers"], 6)

                    swa_plan = ghost_pcp.preflight_model("swa-model.gguf", 8192)
                    self.assertEqual(swa_plan["n_gpu_layers"], 6)
                    self.assertIn("swa_full_kv", swa_plan["kv_method"])

                    split_plan = ghost_pcp.preflight_model("big-00001-of-00002.gguf", 4096)
                    self.assertEqual(split_plan["part_count"], 2)
                    self.assertEqual(split_plan["n_gpu_layers"], 4)

                    # CHECK FIT credits resident VRAM via preflight_endpoint
                    client = TestClient(ghost_pcp.app)
                    headers = {"Authorization": f"Bearer {ghost_pcp.PAIRING_TOKEN}"} if ghost_pcp.PAIRING_TOKEN else {}
                    low_vram_mock = [{"name": "Mock GPU 12G", "total_bytes": 12 * 1024**3, "free_bytes": 1 * 1024**3}]
                    with patch.object(ghost_pcp, "_probe_gpu_devices", return_value=low_vram_mock):
                        ghost_pcp.STATE.llm = object()
                        ghost_pcp.STATE.loaded_model = "previous.gguf"
                        ghost_pcp.STATE.loaded_vram_bytes = 9 * 1024**3
                        resp = client.post("/v1/preflight", json={"model": "swa-model.gguf", "n_ctx": 8192}, headers=headers)
                        self.assertEqual(resp.status_code, 200)
                        data = resp.json()
                        self.assertEqual(data["n_gpu_layers"], 6)
                        self.assertTrue(any("Credited" in w for w in data["warnings"]))
        finally:
            ghost_pcp.STATE.llm = orig_llm
            ghost_pcp.STATE.loaded_model = orig_model
            ghost_pcp.STATE.loaded_vram_bytes = orig_vram

    def test_load_model_automatic_oom_fallback_recovery(self):
        import ghost_pcp

        fake_llm = MagicMock()
        orig_llm = ghost_pcp.STATE.llm
        orig_model = ghost_pcp.STATE.loaded_model
        orig_gpu = ghost_pcp.STATE.loaded_gpu_layers
        orig_vram = ghost_pcp.STATE.loaded_vram_bytes
        try:
            with tempfile.TemporaryDirectory() as tmp:
                mdir = Path(tmp) / "ghost_models"
                mdir.mkdir()
                (mdir / "big.gguf").write_bytes(b"GGUF")
                preflight_res = {
                    "n_gpu_layers": 20,
                    "total_layers": 20,
                    "kv_type": int(ghost_pcp.llama_cpp.GGML_TYPE_Q8_0),
                    "kv_cache_type": "Q8_0",
                    "offload_kqv": True,
                    "predicted_gpu_bytes": 9 * 1024**3,
                    "mmproj_model": None,
                    "vision_capable": False,
                    "warnings": [],
                }
                calls = []

                def llama_side_effect(**kwargs):
                    calls.append((kwargs["n_gpu_layers"], kwargs["type_k"], kwargs["offload_kqv"]))
                    if kwargs["n_gpu_layers"] > 10:
                        raise RuntimeError("CUDA out of memory")
                    return fake_llm

                with patch.object(ghost_pcp, "MODEL_DIR", mdir), patch.object(
                    ghost_pcp, "preflight_model", return_value=preflight_res
                ), patch.object(ghost_pcp, "_measure_free_vram_bytes", side_effect=[10 * 1024**3, 3 * 1024**3]), patch.object(
                    ghost_pcp, "Llama", side_effect=llama_side_effect
                ):
                    ghost_pcp.STATE.llm = None
                    res = ghost_pcp.load_model("big.gguf", 8192)
                    self.assertEqual(res["n_gpu_layers"], 10)
                    self.assertEqual(ghost_pcp.STATE.loaded_gpu_layers, 10)
                    self.assertGreaterEqual(len(calls), 2)
                    self.assertTrue(any("Stepped down" in w for w in res["warnings"]))
        finally:
            ghost_pcp.STATE.llm = orig_llm
            ghost_pcp.STATE.loaded_model = orig_model
            ghost_pcp.STATE.loaded_gpu_layers = orig_gpu
            ghost_pcp.STATE.loaded_vram_bytes = orig_vram

    def test_harmony_channel_normalizer_across_chunk_boundaries(self):
        import ghost_pcp

        sample = (
            "<|start|>assistant<|channel|>analysis<|message|>private thought"
            "<|end|><|start|>assistant<|channel|>final<|message|>Final answer!<|return|>"
        )
        for width in range(1, len(sample) + 1):
            norm = ghost_pcp._ChannelNormalizer()
            gate_hide = ghost_pcp._ThinkGate(show_reasoning=False)
            hidden_out = []
            shown_out = []
            for idx in range(0, len(sample), width):
                chunk = norm.feed(sample[idx:idx + width])
                if chunk:
                    shown_out.append(chunk)
                    hidden_out.append(gate_hide.feed(chunk))
            tail = norm.flush()
            if tail:
                shown_out.append(tail)
                hidden_out.append(gate_hide.feed(tail))
            hidden_out.append(gate_hide.flush())
            self.assertEqual("".join(shown_out), "<think>private thought</think>Final answer!")
            self.assertEqual("".join(hidden_out), "Final answer!")

        self.assertEqual(ghost_pcp._clean_text_for_speech(sample), "Final answer!")
        self.assertEqual(
            ghost_pcp._clean_text_for_speech("<thought>step</thought> [THINK]more[/THINK] Spoke."),
            "Spoke.",
        )

    def test_physical_cores_disk_guard_auto_mount_overflow_and_telemetry(self):
        import os
        import ghost_pcp
        from fastapi.testclient import TestClient

        phys = ghost_pcp._detect_physical_cores()
        self.assertGreaterEqual(phys, 1)
        self.assertLessEqual(phys, os.cpu_count() or 64)

        orig_idx = ghost_pcp.PCP_INDEX
        orig_llm = ghost_pcp.STATE.llm
        orig_vram = ghost_pcp.STATE.loaded_vram_bytes
        orig_gpu = ghost_pcp.STATE.loaded_gpu_layers
        orig_ctx = ghost_pcp.STATE.loaded_context_size
        orig_sigs = set(ghost_pcp.STATE.auto_archived_signatures)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                mdir = base / "ghost_models"
                mdir.mkdir()
                (mdir / "alpha.gguf").write_bytes(b"GGUF")
                (mdir / "beta.gguf").write_bytes(b"GGUF")
                pdir = base / "pcp_data"
                pdir.mkdir()
                settings_file = base / "ghost_pcp_settings.json"
                settings_file.write_text(json.dumps({"model": "alpha.gguf", "auto_mount_model": True}), encoding="utf-8")

                # 1. Disk space guard rejects huge preset when free space is tiny
                fake_usage = shutil._ntuple_diskusage(10 * 1024**3, 9 * 1024**3, 500 * 1024**2)
                client = TestClient(ghost_pcp.app)
                headers = {"Authorization": f"Bearer {ghost_pcp.PAIRING_TOKEN}"} if ghost_pcp.PAIRING_TOKEN else {}
                with patch.object(ghost_pcp, "MODEL_DIR", mdir), patch.object(
                    ghost_pcp.shutil, "disk_usage", return_value=fake_usage
                ):
                    dl_resp = client.post("/v1/models/download", json={"catalog_id": "qwen3-8b-q4km"}, headers=headers)
                    self.assertEqual(dl_resp.status_code, 400)
                    self.assertIn("Insufficient free disk space", dl_resp.json()["detail"])

                # 2. Persona preferred_model wins over settings.model for auto-mount
                with patch.object(ghost_pcp, "MODEL_DIR", mdir), patch.object(
                    ghost_pcp, "SETTINGS_PATH", settings_file
                ), patch.object(ghost_pcp, "PCP_DATA_DIR", pdir):
                    ghost_pcp._save_persona_registry({
                        "active_persona_id": "p1",
                        "personas": [{
                            "id": "p1",
                            "name": "Max",
                            "folder": ".",
                            "preferred_model": "beta.gguf",
                        }],
                    })
                    picked = ghost_pcp._pick_auto_mount_target()
                    self.assertIsNotNone(picked)
                    self.assertEqual(picked[0], "beta.gguf")

                # 3. Overflow auto-archive saves evicted turns once and avoids duplicating on SAVE & CLEAR
                appended_calls = []

                class MockIdx:
                    ready = True
                    data_dir = pdir
                    file_count = 1
                    passage_count = 5

                    def search_formatted(self, q, limit=4):
                        return []

                    def append_session(self, msgs, timestamp_str=None, continuity_note=None):
                        appended_calls.append(list(msgs))
                        return {
                            "saved_to": "ghost_pcp_01.md",
                            "timestamp": timestamp_str or "now",
                            "turns_saved": len(msgs),
                            "passages_added": len(msgs),
                            "total_passages": 5 + len(appended_calls),
                        }

                ghost_pcp.PCP_INDEX = MockIdx()
                ghost_pcp.STATE.auto_archived_signatures.clear()
                long_turns = [
                    ghost_pcp.Message(role="user" if i % 2 == 0 else "assistant", content=f"Turn {i} " + ("x" * 900))
                    for i in range(10)
                ]
                with patch.object(ghost_pcp, "SETTINGS_PATH", settings_file), patch.object(
                    ghost_pcp, "PCP_DATA_DIR", pdir
                ):
                    req = ghost_pcp.ChatRequest(
                        model="alpha.gguf",
                        messages=long_turns,
                        max_tokens=256,
                        use_pcp=True,
                    )
                    ghost_pcp.STATE.loaded_context_size = 1024
                    ghost_pcp._prepare_pcp_messages(req)
                    self.assertEqual(len(appended_calls), 1)
                    evicted_count = len(appended_calls[0])
                    self.assertGreater(evicted_count, 0)
                    self.assertEqual(ghost_pcp.STATE.last_turn_meta["auto_archived_turns"], evicted_count)

                    # Re-running with same prefix does NOT duplicate auto-archived turns
                    ghost_pcp._prepare_pcp_messages(req)
                    self.assertEqual(len(appended_calls), 1)

                    # SAVE & CLEAR skips auto-archived turns and only persists remaining recent turns
                    save_resp = client.post(
                        "/v1/pcp/save-session",
                        json={"messages": [m.model_dump() for m in long_turns], "capture_continuity": False},
                        headers=headers,
                    )
                    self.assertEqual(save_resp.status_code, 200)
                    self.assertEqual(len(appended_calls), 2)
                    self.assertEqual(len(appended_calls[1]), len(long_turns) - evicted_count)
                    self.assertEqual(len(ghost_pcp.STATE.auto_archived_signatures), 0)

                # 4. Telemetry includes prefill_sec, vram_gb, and gpu_layers
                class FakeStreamLLM:
                    def create_chat_completion(self, **kwargs):
                        return iter([{"choices": [{"delta": {"content": "hello"}}]}])

                ghost_pcp.STATE.llm = FakeStreamLLM()
                ghost_pcp.STATE.loaded_vram_bytes = int(8.5 * 1024**3)
                ghost_pcp.STATE.loaded_gpu_layers = 40
                gen_id = ghost_pcp.STATE.begin_generation(streaming=True)
                with patch.object(ghost_pcp, "SETTINGS_PATH", settings_file):
                    stream = ghost_pcp._stream_generator(
                        ghost_pcp.ChatRequest(model="alpha.gguf", messages=[{"role": "user", "content": "hi"}], stream=True),
                        [{"role": "user", "content": "hi"}],
                        gen_id,
                        show_reasoning=False,
                        turn_meta={"prompt_tokens_est": 900, "n_ctx": 1024, "ctx_pct": 88},
                    )
                    joined = "".join(stream)
                self.assertIn('"prefill_sec":', joined)
                self.assertIn('"vram_gb": 8.5', joined)
                self.assertIn('"gpu_layers": 40', joined)
        finally:
            ghost_pcp.PCP_INDEX = orig_idx
            ghost_pcp.STATE.llm = orig_llm
            ghost_pcp.STATE.loaded_vram_bytes = orig_vram
            ghost_pcp.STATE.loaded_gpu_layers = orig_gpu
            ghost_pcp.STATE.loaded_context_size = orig_ctx
            ghost_pcp.STATE.auto_archived_signatures = orig_sigs

    def test_info_theme_settings_bulk_profile_apply_and_prompt_caps(self):
        import ghost_pcp
        import persona

        # 1. Prompt prefix hard-caps long never_forget & notes at 600 chars
        long_anchor = "A" * 900
        long_notes = "B" * 900
        prefix = persona.build_persona_prompt_prefix(
            name="Orion",
            never_forget=long_anchor,
            notes=long_notes,
        )
        self.assertIn("A" * 600, prefix)
        self.assertNotIn("A" * 601, prefix)
        self.assertIn("B" * 600, prefix)
        self.assertNotIn("B" * 601, prefix)

        headers = {"Authorization": f"Bearer {ghost_pcp.PAIRING_TOKEN}"} if ghost_pcp.PAIRING_TOKEN else {}
        client = TestClient(ghost_pcp.app)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = root / "pcp_data"
            mdir = root / "ghost_models"
            pdir.mkdir(parents=True, exist_ok=True)
            mdir.mkdir(parents=True, exist_ok=True)
            settings_file = root / "ghost_pcp_settings.json"
            orig_idx = ghost_pcp.PCP_INDEX
            try:
                ghost_pcp.PCP_INDEX = None
                with patch.object(ghost_pcp, "PCP_DATA_DIR", pdir), patch.object(
                    ghost_pcp, "MODEL_DIR", mdir
                ), patch.object(ghost_pcp, "SETTINGS_PATH", settings_file), patch.object(
                    ghost_pcp, "PCPIndex", lambda d, **kw: PCPIndex(d, cache_dir=d, model=FakeEmbedder(), cache_only=kw.get("cache_only", False))
                ):
                    # 2. /v1/info reports version, backend, and local paths
                    info_resp = client.get("/v1/info", headers=headers)
                    self.assertEqual(info_resp.status_code, 200)
                    info_data = info_resp.json()
                    self.assertEqual(info_data["version"], ghost_pcp.APP_VERSION)
                    self.assertEqual(info_data["publisher"], "Wilde Mind Press")
                    self.assertEqual(info_data["website_url"], "https://ghost.wildemindpress.com")
                    self.assertEqual(info_data["contact_email"], "info@wildemindpress.com")
                    for info_key in ("python_version", "physical_cores", "is_frozen", "resident_model", "paths"):
                        self.assertIn(info_key, info_data)
                    for key in ("app_dir", "model_dir", "pcp_data_dir", "pocket_dir", "stt_dir", "settings_path", "log_path"):
                        self.assertIn(key, info_data["paths"])
                    html_src = (ROOT / "ghost_pcp.html").read_text(encoding="utf-8")
                    self.assertIn("info.python_version", html_src)
                    self.assertIn("info.resident_model", html_src)
                    readme_src = (ROOT / "README.md").read_text(encoding="utf-8")
                    for wmp_token in ("Wilde Mind Press", "https://ghost.wildemindpress.com", "info@wildemindpress.com"):
                        self.assertIn(wmp_token, html_src)
                        self.assertIn(wmp_token, readme_src)

                    # 3. Settings persist ui_theme, ui_icon_style, default_user_name
                    cur = client.get("/v1/settings", headers=headers).json()
                    cur.update({
                        "ui_theme": "phosphor-terminal",
                        "ui_icon_style": "minimal",
                        "default_user_name": "Kelly",
                    })
                    post_resp = client.post("/v1/settings", json=cur, headers=headers)
                    self.assertEqual(post_resp.status_code, 200)
                    saved = client.get("/v1/settings", headers=headers).json()
                    self.assertEqual(saved["ui_theme"], "phosphor-terminal")
                    self.assertEqual(saved["ui_icon_style"], "minimal")
                    self.assertEqual(saved["default_user_name"], "Kelly")

                    # 4. Create two personas (one without user_name), verify default_user_name fallback, then bulk-apply
                    p1 = client.post("/v1/personas", json={"name": "Orion", "user_name": "", "activate": True}, headers=headers).json()["persona"]
                    p2 = client.post("/v1/personas", json={"name": "Nova", "user_name": "OldName", "activate": False}, headers=headers).json()["persona"]

                    prepared, _ = ghost_pcp._prepare_pcp_messages(
                        ghost_pcp.ChatRequest(model="test.gguf", messages=[{"role": "user", "content": "check"}], use_pcp=False)
                    )
                    sys_msg = prepared[0]["content"]
                    self.assertIn("Kelly", sys_msg)

                    bulk = client.post(
                        "/v1/personas/apply-profile",
                        json={
                            "user_name": "Capt. Kelly",
                            "tts_voice": "kara",
                            "preferred_model": "model-x.gguf",
                            "apply_user_name": True,
                            "apply_voice": True,
                            "apply_model": True,
                        },
                        headers=headers,
                    )
                    self.assertEqual(bulk.status_code, 200)
                    self.assertEqual(bulk.json()["updated_count"], 2)
                    listed = {p["id"]: p for p in client.get("/v1/personas", headers=headers).json()["personas"]}
                    for pid in (p1["id"], p2["id"]):
                        self.assertEqual(listed[pid]["user_name"], "Capt. Kelly")
                        self.assertEqual(listed[pid]["tts_voice"], "kara")
                        self.assertEqual(listed[pid]["preferred_model"], "model-x.gguf")
            finally:
                ghost_pcp.PCP_INDEX = orig_idx

    def test_dry_sampler_settings_and_chain_order(self):
        import ghost_pcp

        self.assertEqual(ghost_pcp.DEFAULT_SETTINGS["dry_multiplier"], 0.0)
        self.assertEqual(ghost_pcp.LoaderSettings(dry_multiplier=0.8).dry_multiplier, 0.8)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ghost_pcp, "SETTINGS_PATH", Path(tmp) / "settings.json"
        ):
            settings_path = Path(tmp) / "settings.json"
            settings_path.write_text(json.dumps({"dry_multiplier": 0.8}), encoding="utf-8")

            req_default = ghost_pcp.ChatRequest(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
            )
            args_default = ghost_pcp._chat_completion_args(req_default, req_default.messages)
            for key in ("dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers"):
                self.assertNotIn(key, args_default)
            self.assertEqual(
                ghost_pcp.STATE.active_dry_config,
                {
                    "dry_multiplier": 0.8,
                    "dry_base": ghost_pcp.DRY_DEFAULT_BASE,
                    "dry_allowed_length": ghost_pcp.DRY_DEFAULT_ALLOWED_LENGTH,
                    "dry_penalty_last_n": ghost_pcp.DRY_DEFAULT_PENALTY_LAST_N,
                    "dry_sequence_breakers": list(ghost_pcp.DRY_DEFAULT_SEQUENCE_BREAKERS),
                },
            )

            req_override = ghost_pcp.ChatRequest(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                dry_multiplier=1.25,
                dry_base=2.0,
                dry_allowed_length=3,
                dry_penalty_last_n=512,
                dry_sequence_breakers=["\n", ":"],
            )
            args_override = ghost_pcp._chat_completion_args(req_override, req_override.messages)
            self.assertNotIn("dry_multiplier", args_override)
            self.assertEqual(
                ghost_pcp.STATE.active_dry_config,
                {
                    "dry_multiplier": 1.25,
                    "dry_base": 2.0,
                    "dry_allowed_length": 3,
                    "dry_penalty_last_n": 512,
                    "dry_sequence_breakers": ["\n", ":"],
                },
            )

            req_off = ghost_pcp.ChatRequest(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                dry_multiplier=0.0,
            )
            ghost_pcp._chat_completion_args(req_off, req_off.messages)
            self.assertIsNone(ghost_pcp.STATE.active_dry_config)

        calls: List[Tuple[str, Any]] = []

        class FakeSampler:
            def add_dry(self, model, dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers):
                calls.append(("add_dry", (model, dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers)))

            def add_penalties(self, **kwargs):
                calls.append(("add_penalties", kwargs))

            def add_grammar(self, model, grammar):
                calls.append(("add_grammar", (model, grammar)))

            def add_top_k(self, k):
                calls.append(("add_top_k", k))

            def add_typical(self, p, min_keep=1):
                calls.append(("add_typical", (p, min_keep)))

            def add_min_p(self, p, min_keep=1):
                calls.append(("add_min_p", (p, min_keep)))

            def add_top_p(self, p, min_keep=1):
                calls.append(("add_top_p", (p, min_keep)))

            def add_temp(self, temp):
                calls.append(("add_temp", temp))

            def add_dist(self, seed):
                calls.append(("add_dist", seed))

            def add_greedy(self):
                calls.append(("add_greedy", None))

            def add_mirostat(self, *a):
                calls.append(("add_mirostat", a))

            def add_mirostat_v2(self, *a):
                calls.append(("add_mirostat_v2", a))

            def add_custom(self, fn):
                calls.append(("add_custom", fn))

            def accept(self, tok):
                calls.append(("accept", tok))

        class FakeLLM:
            _model = object()
            _n_vocab = 32000
            last_n_tokens_size = 1024
            _seed = 12345
            _input_ids = []

            def orig_init(
                self,
                top_k=40,
                top_p=0.95,
                min_p=0.05,
                typical_p=1.0,
                temp=0.80,
                repeat_penalty=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                tfs_z=1.0,
                mirostat_mode=0,
                mirostat_eta=0.1,
                mirostat_tau=5.0,
                penalize_nl=True,
                logits_processor=None,
                grammar=None,
            ):
                calls.append(("orig_init", temp))
                return FakeSampler()

        fake_llm = FakeLLM()
        off_sampler = ghost_pcp._build_sampler_with_dry(
            fake_llm,
            fake_llm.orig_init,
            None,
            [11, 22],
            temp=0.7,
        )
        self.assertIsInstance(off_sampler, FakeSampler)
        self.assertEqual([c[0] for c in calls], ["orig_init", "accept", "accept"])

        calls.clear()
        with patch("llama_cpp._internals.LlamaSampler", FakeSampler):
            dry_sampler = ghost_pcp._build_sampler_with_dry(
                fake_llm,
                fake_llm.orig_init,
                {
                    "dry_multiplier": 0.8,
                    "dry_base": 1.75,
                    "dry_allowed_length": 2,
                    "dry_penalty_last_n": 1024,
                    "dry_sequence_breakers": ["\n", ":", "{", "}"],
                },
                [99],
                top_k=64,
                min_p=0.08,
                top_p=0.95,
                temp=1.0,
            )
        self.assertIsInstance(dry_sampler, FakeSampler)
        op_names = [c[0] for c in calls]
        self.assertEqual(
            op_names,
            [
                "add_dry",
                "add_penalties",
                "add_top_k",
                "add_typical",
                "add_min_p",
                "add_top_p",
                "add_temp",
                "add_dist",
                "accept",
            ],
        )
        self.assertEqual(calls[0][1][1:], (0.8, 1.75, 2, 1024, ["\n", ":", "{", "}"]))
        self.assertEqual(calls[-1], ("accept", 99))

    def test_rag_and_system_prompt_toggles_isolation(self):
        import ghost_pcp

        self.assertTrue(ghost_pcp.DEFAULT_SETTINGS["system_prompt_enabled"])
        self.assertFalse(ghost_pcp.LoaderSettings(system_prompt_enabled=False, pcp_enabled=False).system_prompt_enabled)

        class FakeIndex:
            ready = True

            def __init__(self, data_dir: Path):
                self.data_dir = data_dir

            def search_formatted(self, query: str, limit: int = 4):
                return ["[Memory timing: Yesterday] USER: test\nASSISTANT: remembered fact from archive"]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "pcp_data"
            persona_dir = pdir / "personas" / "max"
            persona_dir.mkdir(parents=True, exist_ok=True)
            (pdir / "personas.json").write_text(
                json.dumps({
                    "active_persona_id": "max",
                    "personas": [{
                        "id": "max",
                        "name": "MAX",
                        "folder": "personas/max",
                        "user_name": "Kelly",
                        "never_forget": "Never forget secret anchor.",
                        "notes": "Custom persona notes.",
                        "continuity_notes": "Last chat continuity note.",
                    }],
                }),
                encoding="utf-8",
            )
            (persona_dir / "facts.json").write_text(
                json.dumps([{"subject": "Dog", "fact": "Named Comet", "aliases": "pet", "pinned": True}]),
                encoding="utf-8",
            )
            settings_file = root / "settings.json"
            settings_file.write_text(
                json.dumps({"system_prompt": "External custom instruction."}),
                encoding="utf-8",
            )

            orig_idx = ghost_pcp.PCP_INDEX
            try:
                ghost_pcp.PCP_INDEX = FakeIndex(persona_dir)
                with patch.object(ghost_pcp, "PCP_DATA_DIR", pdir), patch.object(
                    ghost_pcp, "SETTINGS_PATH", settings_file
                ):
                    # 1. Both OFF: pure raw weights test (no system prompt, no facts, no temporal anchor, no RAG)
                    raw_msgs, _ = ghost_pcp._prepare_pcp_messages(
                        ghost_pcp.ChatRequest(
                            model="test-model",
                            messages=[
                                {"role": "system", "content": "Incoming external system prompt"},
                                {"role": "user", "content": "Hey MAX, tell me about Comet."},
                            ],
                            use_pcp=False,
                            use_system_prompt=False,
                        )
                    )
                    self.assertEqual(len(raw_msgs), 1)
                    self.assertEqual(raw_msgs[0]["role"], "user")
                    self.assertEqual(raw_msgs[0]["content"], "Hey MAX, tell me about Comet.")
                    self.assertFalse(ghost_pcp.STATE.last_turn_meta["use_pcp"])
                    self.assertFalse(ghost_pcp.STATE.last_turn_meta["use_system_prompt"])

                    # 2. RAG ON + System Prompts OFF: only ARCHIVE EXCERPTS without persona/rules/facts
                    rag_only_msgs, _ = ghost_pcp._prepare_pcp_messages(
                        ghost_pcp.ChatRequest(
                            model="test-model",
                            messages=[{"role": "user", "content": "Hey MAX, tell me about Comet."}],
                            use_pcp=True,
                            use_system_prompt=False,
                        )
                    )
                    self.assertEqual(rag_only_msgs[0]["role"], "system")
                    sys_rag_only = rag_only_msgs[0]["content"]
                    self.assertIn("ARCHIVE EXCERPTS:", sys_rag_only)
                    self.assertIn("remembered fact from archive", sys_rag_only)
                    self.assertNotIn("SOURCE-TRUTH RULES", sys_rag_only)
                    self.assertNotIn("CORE FACTS", sys_rag_only)
                    self.assertNotIn("TEMPORAL ANCHOR", sys_rag_only)
                    self.assertNotIn("Your name is MAX", sys_rag_only)

                    # 3. RAG OFF + System Prompts ON: persona/facts/rules present, no ARCHIVE EXCERPTS
                    prompt_only_msgs, _ = ghost_pcp._prepare_pcp_messages(
                        ghost_pcp.ChatRequest(
                            model="test-model",
                            messages=[{"role": "user", "content": "Hey MAX, tell me about Comet."}],
                            use_pcp=False,
                            use_system_prompt=True,
                        )
                    )
                    sys_prompt_only = prompt_only_msgs[0]["content"]
                    self.assertIn("Your name is MAX", sys_prompt_only)
                    self.assertIn("CORE FACTS & RELATIONSHIPS:", sys_prompt_only)
                    self.assertIn("TEMPORAL ANCHOR:", sys_prompt_only)
                    self.assertNotIn("ARCHIVE EXCERPTS:", sys_prompt_only)
            finally:
                ghost_pcp.PCP_INDEX = orig_idx

    def test_start_cloudflare_tunnel_uses_devnull_and_reports_early_exit(self):
        import ghost_pcp
        import io
        import time

        recorded_kwargs: Dict[str, Any] = {}

        class FakeProc:
            def __init__(self, lines: List[str], returncode: Optional[int]):
                self.stdout = io.StringIO("".join(lines))
                self._rc = returncode

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                return self._rc

        def wait_for_tunnel_idle(timeout=2.0):
            deadline = time.time() + timeout
            while ghost_pcp.TUNNEL_STATE.starting and time.time() < deadline:
                time.sleep(0.01)

        orig_proc = ghost_pcp.TUNNEL_STATE.process
        orig_url = ghost_pcp.TUNNEL_STATE.public_url
        orig_err = ghost_pcp.TUNNEL_STATE.error
        orig_starting = ghost_pcp.TUNNEL_STATE.starting
        try:
            # 1. Early exit without URL must capture exit code and detail in TUNNEL_STATE.error
            ghost_pcp.TUNNEL_STATE.process = None
            ghost_pcp.TUNNEL_STATE.public_url = None
            ghost_pcp.TUNNEL_STATE.error = None
            ghost_pcp.TUNNEL_STATE.starting = False

            def fake_popen_fail(cmd, **kwargs):
                recorded_kwargs.clear()
                recorded_kwargs.update(kwargs)
                return FakeProc(["ERR failed to connect to edge\n"], returncode=1)

            with patch.object(ghost_pcp, "_find_or_download_cloudflared", return_value=Path("cloudflared.exe")), patch.object(
                ghost_pcp.subprocess, "Popen", side_effect=fake_popen_fail
            ):
                ghost_pcp.start_cloudflare_tunnel()
                wait_for_tunnel_idle()

            self.assertEqual(recorded_kwargs.get("stdin"), ghost_pcp.subprocess.DEVNULL)
            self.assertEqual(recorded_kwargs.get("bufsize"), 1)
            self.assertIsNone(ghost_pcp.TUNNEL_STATE.public_url)
            self.assertIn("code 1", ghost_pcp.TUNNEL_STATE.error or "")
            self.assertIn("ERR failed to connect to edge", ghost_pcp.TUNNEL_STATE.error or "")

            # 2. Successful URL line clears starting and records public_url
            ghost_pcp.TUNNEL_STATE.process = None
            ghost_pcp.TUNNEL_STATE.public_url = None
            ghost_pcp.TUNNEL_STATE.error = None
            ghost_pcp.TUNNEL_STATE.starting = False

            def fake_popen_ok(cmd, **kwargs):
                return FakeProc(
                    ["INF | https://sample-ghost-tunnel.trycloudflare.com |\n"],
                    returncode=None,
                )

            with patch.object(ghost_pcp, "_find_or_download_cloudflared", return_value=Path("cloudflared.exe")), patch.object(
                ghost_pcp.subprocess, "Popen", side_effect=fake_popen_ok
            ):
                ghost_pcp.start_cloudflare_tunnel()
                wait_for_tunnel_idle()

            self.assertEqual(ghost_pcp.TUNNEL_STATE.public_url, "https://sample-ghost-tunnel.trycloudflare.com")
            self.assertIsNone(ghost_pcp.TUNNEL_STATE.error)
        finally:
            ghost_pcp.TUNNEL_STATE.process = orig_proc
            ghost_pcp.TUNNEL_STATE.public_url = orig_url
            ghost_pcp.TUNNEL_STATE.error = orig_err
            ghost_pcp.TUNNEL_STATE.starting = orig_starting

    def test_hf_model_search_keyword_and_quant_fallback(self):
        import ghost_pcp
        import requests
        from fastapi.testclient import TestClient

        headers = {"Authorization": f"Bearer {ghost_pcp.PAIRING_TOKEN}"} if ghost_pcp.PAIRING_TOKEN else {}
        client = TestClient(ghost_pcp.app)

        seen_terms: List[str] = []

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self._payload

        def fake_get(url, params=None, **kwargs):
            term = str((params or {}).get("search") or "")
            seen_terms.append(term)
            if term == "gemma-4-12b-heretic-q6":
                return FakeResp([
                    {"id": "hjhfgfxj/gemma-4-12B-it-heretic-v1-Q6_K-GGUF", "downloads": 165, "likes": 0, "private": False},
                ])
            return FakeResp([
                {"id": "culturerevolt/gemma-4-12b-heretic-abliterated-GGUF", "downloads": 153662, "likes": 108, "private": False},
                {"id": "secret/private-repo", "downloads": 999999, "likes": 999, "private": True},
                {"id": "hjhfgfxj/gemma-4-12B-it-heretic-v1-Q6_K-GGUF", "downloads": 165, "likes": 0, "private": False},
                {"id": "igorls/gemma-4-12B-it-heretic-GGUF", "downloads": 26601, "likes": 83, "private": False},
            ])

        with patch.object(requests, "get", side_effect=fake_get):
            bad_resp = client.get("/v1/models/hf-search?q=   ", headers=headers)
            self.assertEqual(bad_resp.status_code, 400)

            ok_resp = client.get("/v1/models/hf-search?q=gemma-4-12b-heretic-q6", headers=headers)
            self.assertEqual(ok_resp.status_code, 200)
            body = ok_resp.json()
            self.assertEqual(body["preferred_quant"], "q6")
            self.assertEqual(seen_terms, ["gemma-4-12b-heretic-q6", "gemma 4 12b heretic"])
            repo_ids = [r["repo_id"] for r in body["results"]]
            self.assertEqual(
                repo_ids,
                [
                    "culturerevolt/gemma-4-12b-heretic-abliterated-GGUF",
                    "igorls/gemma-4-12B-it-heretic-GGUF",
                    "hjhfgfxj/gemma-4-12B-it-heretic-v1-Q6_K-GGUF",
                ],
            )
            self.assertNotIn("secret/private-repo", repo_ids)

    def test_mobile_menu_css_and_hamburger_icon(self):
        html_text = Path(__file__).resolve().parent.parent.joinpath("ghost_pcp.html").read_text(encoding="utf-8")
        style_start = html_text.index("<style>") + len("<style>")
        style_end = html_text.index("</style>")
        css_text = html_text[style_start:style_end]

        depth = 0
        for line_no, line in enumerate(css_text.splitlines(), 1):
            for ch in line:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    self.assertGreaterEqual(depth, 0, f"Extra closing brace in <style> at offset line {line_no}")
        self.assertEqual(depth, 0, "Unbalanced braces in <style>")

        self.assertIn(".mobile-hamburger svg {", css_text)
        mobile_media_idx = css_text.index("@media (max-width: 760px)")
        mobile_css = css_text[mobile_media_idx:]
        self.assertIn(".side-rail:not(.expanded) .rail-label", mobile_css)
        self.assertIn(".side-rail:not(.expanded) .rail-brand", mobile_css)
        self.assertIn("display: inline;", mobile_css)

        btn_idx = html_text.index('id="mobile-menu-button"')
        btn_snippet = html_text[btn_idx:btn_idx + 350]
        self.assertIn("<svg", btn_snippet)
        self.assertIn('stroke="currentColor"', btn_snippet)

    def test_live_clock_injection_and_persona_aware_query_expansion(self):
        from unittest import mock
        import ghost_pcp

        captured = {}

        class CapturingIndex:
            ready = True
            data_dir = Path(".").resolve()

            def search_formatted(self, query, limit=4, extra_queries=None):
                captured["query"] = query
                captured["limit"] = limit
                captured["extra_queries"] = list(extra_queries or ())
                return ["Max Orion Wilde birthday October 17, 1985"]

        req = ghost_pcp.ChatRequest(
            model="test-model",
            messages=[
                ghost_pcp.Message(role="user", content="tell me who you are"),
                ghost_pcp.Message(role="assistant", content="I am the storm."),
                ghost_pcp.Message(role="user", content="Tell me your full name please. And birthday."),
            ],
            use_web=False,
            use_pcp=True,
            use_system_prompt=True,
        )
        fake_persona = {
            "id": "default",
            "name": "Max Orion Wilde",
            "folder": ".",
            "user_name": "Kel",
            "never_forget": "",
            "notes": "",
            "continuity_notes": "",
        }
        with mock.patch.object(ghost_pcp, "PCP_INDEX", CapturingIndex()), \
             mock.patch.object(ghost_pcp, "_resolve_persona_folder", return_value=Path(".").resolve()), \
             mock.patch.object(ghost_pcp, "_get_active_persona", return_value=fake_persona), \
             mock.patch.object(ghost_pcp, "_load_persona_facts", return_value=[]):
            prepared, _sr = ghost_pcp._prepare_pcp_messages(req)

        # Standalone question should NOT be drowned out by dramatic prior assistant turns
        self.assertEqual(captured["query"], "Tell me your full name please. And birthday.")
        self.assertTrue(any("Max Orion Wilde's" in q for q in captured["extra_queries"]))
        # System prompt retains static date anchor while latest user turn gets live clock time
        self.assertIn("Current local date:", prepared[0]["content"])
        self.assertIn("[Current local time:", prepared[-1]["content"])

    def test_pcp_index_extra_queries_and_historical_recency_guard(self):
        import pcp_retrieval

        class FakeBGE:
            def encode(self, texts, normalize_embeddings=True, **kwargs):
                import numpy as _np
                vecs = []
                for t in texts:
                    low = t.lower()
                    if "october 17" in low or "max orion wilde" in low:
                        vecs.append([0.85, 0.52, 0.0])
                    elif "chat" in low or "recent" in low:
                        vecs.append([0.78, 0.62, 0.0])
                    else:
                        vecs.append([0.75, 0.55, 0.0])
                arr = _np.asarray(vecs, dtype=_np.float32)
                norms = _np.linalg.norm(arr, axis=1, keepdims=True)
                return arr / _np.maximum(norms, 1e-6)

        with tempfile.TemporaryDirectory() as td:
            pcp_dir = Path(td)
            (pcp_dir / "ghost_pcp_01.md").write_text(
                "**USER:** Ask about Max Orion Wilde\n\n**AI:** Birthday October 17, 1985.\n\n"
                "<!-- PCP_SESSION_BOUNDARY -->\n\n"
                "## **[SESSION LOG: 2026-12-06 09:00:00]**\n\n"
                "**USER [2026-12-06 09:00:00]:** Random recent chat birthday note.\n",
                encoding="utf-8",
            )
            idx = pcp_retrieval.PCPIndex(pcp_dir, model=FakeBGE())
            res = idx.search_detailed(
                "when is your birthday",
                limit=2,
                extra_queries=["when is Max Orion Wilde's birthday"],
            )
            self.assertEqual(len(res), 2)
            self.assertIn("October 17, 1985", str(res[0]["text"]))

    def test_pocket_tts_voices_settings_and_ui_wiring(self):
        import numpy as _np
        from fastapi.testclient import TestClient
        import ghost_pcp
        import pocket_tts_engine

        ls = ghost_pcp.LoaderSettings(tts_engine="pocket", tts_voice="max")
        self.assertEqual(ls.tts_engine, "pocket")
        # Legacy Piper/Kokoro settings migrate cleanly to Pocket TTS
        self.assertEqual(ghost_pcp.LoaderSettings(tts_engine="piper", tts_voice="silas").tts_engine, "pocket")
        self.assertEqual(ghost_pcp.LoaderSettings(tts_engine="kokoro", tts_voice="max").tts_engine, "pocket")
        self.assertEqual(ghost_pcp.TTSRequest(text="Hello", voice="max", engine="piper").engine, "pocket")
        self.assertEqual(ghost_pcp.TTSRequest(text="Hello", voice="max", engine="kokoro").engine, "pocket")
        tr = ghost_pcp.TTSRequest(text="Hello", voice="max", engine="pocket")
        self.assertEqual(tr.engine, "pocket")

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            vdir = pdir / "voices"
            vdir.mkdir(parents=True)
            empty_res = pocket_tts_engine.scan_pocket_voices(pdir)
            self.assertEqual(empty_res[0]["id"], "default")
            self.assertEqual(empty_res[0]["custom"], "false")

            _np.save(vdir / "max.npy", _np.zeros((1, 32, 1024), dtype=_np.float32))
            voices = pocket_tts_engine.scan_pocket_voices(pdir)
            self.assertEqual(len(voices), 1)
            self.assertEqual(voices[0]["id"], "max")
            self.assertEqual(voices[0]["custom"], "true")

        client = TestClient(ghost_pcp.app)
        resp = client.get("/v1/tts/voices?engine=pocket")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body.get("engine"), "pocket")
        self.assertIsNone(body.get("error"))
        self.assertGreaterEqual(len(body.get("voices", [])), 1)

        html_text = Path(__file__).resolve().parent.parent.joinpath("ghost_pcp.html").read_text(encoding="utf-8")
        self.assertIn('value="pocket"', html_text)
        self.assertIn('id="tts-pocket-fields"', html_text)
        self.assertIn("async function bakePocketVoice()", html_text)
        self.assertNotIn('value="piper"', html_text)
        self.assertNotIn('value="kokoro"', html_text)
        self.assertNotIn("bakeKokoroVoice", html_text)

    def test_repair_gemma4_chat_template_fixes_broken_start_of_turn(self):
        import ghost_pcp

        class FakeGemma4Llama:
            def __init__(self, arch="gemma4", tpl=None):
                self.metadata = {
                    "general.architecture": arch,
                    "tokenizer.chat_template": tpl
                    if tpl is not None
                    else (
                        "{{ bos_token }}{% for message in messages %}"
                        "{{'<start_of_turn>user\\n' + message['content'] + '<end_of_turn>\\n'}}"
                        "{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{% endif %}"
                    ),
                }
                self.chat_format = "gemma"
                self.chat_handler = None
                self._chat_handlers = {}

            def tokenize(self, data, add_bos=False, special=True):
                text = data.decode("utf-8") if isinstance(data, bytes) else str(data)
                if text == "<|turn>":
                    return [105]
                if text == "<end_of_turn>":
                    return [106]
                return [1000, 1001, 1002]

            def token_eos(self):
                return 106

            def token_bos(self):
                return 2

            def detokenize(self, tokens):
                if tokens == [106]:
                    return b"<end_of_turn>"
                if tokens == [2]:
                    return b"<bos>"
                return b""

        fake = FakeGemma4Llama()
        note = ghost_pcp._repair_gemma4_chat_template(fake, requested_chat_format="auto")
        self.assertIsNotNone(note)
        self.assertIn("<|turn>", fake.metadata["tokenizer.chat_template"])
        self.assertNotIn("<start_of_turn>", fake.metadata["tokenizer.chat_template"])
        self.assertIn("<end_of_turn>", fake.metadata["tokenizer.chat_template"])
        self.assertEqual(fake.chat_format, "chat_template.default")
        self.assertIn("chat_template.default", fake._chat_handlers)

        non_gemma4 = FakeGemma4Llama(arch="llama")
        self.assertIsNone(ghost_pcp._repair_gemma4_chat_template(non_gemma4, requested_chat_format="auto"))

        already_valid = FakeGemma4Llama(
            tpl="{{ bos_token }}{{'<|turn>user\\n' + messages[0]['content'] + '<end_of_turn>\\n<|turn>model\\n'}}"
        )
        self.assertIsNone(ghost_pcp._repair_gemma4_chat_template(already_valid, requested_chat_format="auto"))

    def test_role_alternation_front_and_bottom_guards(self):
        import ghost_pcp

        # 1. Turn 11+ slice(0..-20): leading assistant turn with and without system message
        turns_21 = []
        for idx in range(10):
            turns_21.append({"role": "user", "content": f"user turn {idx}"})
            turns_21.append({"role": "assistant", "content": f"assistant turn {idx}"})
        turns_21.append({"role": "user", "content": "turn 11 latest prompt"})
        sliced_20 = turns_21[-20:]
        self.assertEqual(sliced_20[0]["role"], "assistant")

        evicted_no_sys = []
        norm_no_sys = ghost_pcp._normalize_alternating_roles(sliced_20, evicted_out=evicted_no_sys)
        self.assertEqual(norm_no_sys[0]["role"], "user")
        self.assertEqual(norm_no_sys[-1]["role"], "user")
        self.assertEqual(len(evicted_no_sys), 1)
        self.assertEqual(evicted_no_sys[0]["content"], "assistant turn 0")
        for i in range(1, len(norm_no_sys)):
            self.assertNotEqual(norm_no_sys[i - 1]["role"], norm_no_sys[i]["role"])

        with_sys = [{"role": "system", "content": "Anchor prompt."}] + sliced_20
        norm_with_sys = ghost_pcp._fit_messages_to_context(with_sys, n_ctx=8192, max_tokens=512)
        self.assertEqual(norm_with_sys[0]["role"], "system")
        self.assertEqual(norm_with_sys[1]["role"], "user")
        for i in range(2, len(norm_with_sys)):
            self.assertNotEqual(norm_with_sys[i - 1]["role"], norm_with_sys[i]["role"])

        # 2. Odd-count context overflow eviction never leaves leading assistant
        big_msgs = [{"role": "system", "content": "System"}]
        for idx in range(6):
            big_msgs.append({"role": "user", "content": ("u " * 400) + f"#{idx}"})
            big_msgs.append({"role": "assistant", "content": ("a " * 300) + f"#{idx}"})
        big_msgs.append({"role": "user", "content": "latest question"})
        evicted_overflow = []
        fitted = ghost_pcp._fit_messages_to_context(big_msgs, n_ctx=2048, max_tokens=512, evicted_out=evicted_overflow)
        self.assertEqual(fitted[0]["role"], "system")
        self.assertEqual(fitted[1]["role"], "user")
        for i in range(2, len(fitted)):
            self.assertNotEqual(fitted[i - 1]["role"], fitted[i]["role"])
        self.assertGreaterEqual(len(evicted_overflow), 1)

        # 3. Consecutive user+user (plain + multimodal) and assistant+assistant merge cleanly
        img_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        dup_msgs = [
            {"role": "system", "content": "Sys"},
            {"role": "assistant", "content": "orphan leading assistant"},
            {"role": "user", "content": "first orphaned user prompt"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "second user prompt with image"},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ],
            },
            {"role": "assistant", "content": "reply part 1"},
            {"role": "assistant", "content": "reply part 2"},
            {"role": "user", "content": "follow up"},
        ]
        merged = ghost_pcp._normalize_alternating_roles(dup_msgs)
        self.assertEqual([m["role"] for m in merged], ["system", "user", "assistant", "user"])
        self.assertIsInstance(merged[1]["content"], list)
        merged_plain = " ".join(p.get("text", "") for p in merged[1]["content"] if p.get("type") == "text")
        self.assertIn("first orphaned user prompt", merged_plain)
        self.assertIn("second user prompt with image", merged_plain)
        self.assertTrue(any(p.get("type") == "image_url" for p in merged[1]["content"]))
        self.assertIn("reply part 1", merged[2]["content"])
        self.assertIn("reply part 2", merged[2]["content"])

        # 4. Frontend requestCompletionForHistory guards both leading assistant and consecutive roles
        html_src = (ROOT / "ghost_pcp.html").read_text(encoding="utf-8")
        self.assertIn('while (cleanedHistory.length > 0 && cleanedHistory[0].role === "assistant")', html_src)
        self.assertIn("if (prev && prev.role === cloned.role)", html_src)

    def test_v2_version_and_v1_persona_migration(self):
        import ghost_pcp

        self.assertEqual(ghost_pcp.APP_VERSION, "2.0.0")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "pcp_data"
            data_dir.mkdir(parents=True)
            (data_dir / "personas" / "v1-silas").mkdir(parents=True)
            settings_path = root / "settings.json"
            # V1 personas.json missing preferred_lora and lora_scale
            v1_registry = {
                "active_persona_id": "v1-silas",
                "personas": [
                    {
                        "id": "v1-silas",
                        "name": "Silas",
                        "folder": "personas/v1-silas",
                        "user_name": "Kelly",
                        "preferred_model": "gemma-4-12b.gguf",
                    }
                ],
            }
            (data_dir / "personas.json").write_text(json.dumps(v1_registry), encoding="utf-8")
            with patch.object(ghost_pcp, "PCP_DATA_DIR", data_dir), patch.object(
                ghost_pcp, "SETTINGS_PATH", settings_path
            ), patch.object(ghost_pcp, "PCP_INDEX", None), patch.object(
                ghost_pcp, "PAIRING_TOKEN_PATH", data_dir / ".pairing_token"
            ), patch.object(
                ghost_pcp, "PCPIndex", lambda d, **kw: PCPIndex(d, cache_dir=d, model=FakeEmbedder(), cache_only=True)
            ), TestClient(ghost_pcp.app) as client:
                res = client.get("/v1/personas")
                self.assertEqual(res.status_code, 200)
                persona = res.json()["personas"][0]
                self.assertEqual(persona["preferred_lora"], "")
                self.assertEqual(persona["lora_scale"], 1.0)
                self.assertFalse(persona["ghosted_staged"])

                upd = client.put(
                    "/v1/personas/v1-silas",
                    json={"preferred_lora": "silas-lora.gguf", "lora_scale": 0.85},
                )
                self.assertEqual(upd.status_code, 200)
                self.assertEqual(upd.json()["persona"]["preferred_lora"], "silas-lora.gguf")
                self.assertAlmostEqual(upd.json()["persona"]["lora_scale"], 0.85, places=3)

                exported = client.get("/v1/personas/v1-silas/export")
                self.assertEqual(exported.status_code, 200)
                imp = client.post(
                    "/v1/personas/import-bundle",
                    files={"file": ("silas.zip", exported.content, "application/zip")},
                )
                self.assertEqual(imp.status_code, 200)
                imp_p = imp.json()["persona"]
                self.assertEqual(imp_p["preferred_lora"], "silas-lora.gguf")
                self.assertAlmostEqual(imp_p["lora_scale"], 0.85, places=3)

    def test_pcp_ingest_grok_render_strip_and_encrypted_zip_error(self):
        from pcp_ingest import _ENCRYPTED_ZIP_ERROR

        grok_export = [
            {
                "conversation": {"id": "g1", "create_time": "2026-01-10T12:00:00Z"},
                "responses": [
                    {"response": {"sender": "human", "message": "Summarize the telemetry log.", "create_time": "2026-01-10T12:00:01Z"}},
                    {
                        "response": {
                            "sender": "ASSISTANT",
                            "message": (
                                "Telemetry is nominal.<grok:render card_id=\"c1\" card_type=\"citation\"/>\n\n"
                                "<grok:render card_id=\"c2\">hidden payload</grok:render>\n\n"
                                "All channels clear."
                            ),
                            "create_time": "2026-01-10T12:00:02Z",
                        }
                    },
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            summary = ingest_files(
                file_items=[("grok.json", json.dumps(grok_export).encode("utf-8"))],
                output_dir=out_dir,
            )
            self.assertEqual(summary["interactions_kept"], 1)
            vol_text = (out_dir / "ghost_pcp_01.md").read_text(encoding="utf-8")
            self.assertNotIn("grok:render", vol_text.lower())
            self.assertNotIn("hidden payload", vol_text)
            self.assertIn("Telemetry is nominal.", vol_text)
            self.assertIn("All channels clear.", vol_text)

            # Encrypted ZIP raises friendly Character.AI password error
            import struct
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("message.json", b"{}")
            raw_zip = bytearray(buf.getvalue())
            local_off = raw_zip.find(b"PK\x03\x04")
            cd_off = raw_zip.find(b"PK\x01\x02")
            struct.pack_into("<H", raw_zip, local_off + 6, struct.unpack_from("<H", raw_zip, local_off + 6)[0] | 0x0001)
            struct.pack_into("<H", raw_zip, cd_off + 8, struct.unpack_from("<H", raw_zip, cd_off + 8)[0] | 0x0001)
            with self.assertRaises(ValueError) as ctx:
                ingest_files(
                    file_items=[("charai_export.zip", bytes(raw_zip))],
                    output_dir=Path(tmp) / "out_enc",
                )
            self.assertEqual(str(ctx.exception), _ENCRYPTED_ZIP_ERROR)

    def test_ghosted_foundry_chat_slicing_and_author_style_prompt_rotation(self):
        import ghosted_foundry

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "persona"
            pdir.mkdir(parents=True)

            # 1. Chat volume extraction + 40% slicing + DPO bouncer
            chat_lines = ["# **ARCHIVE VOLUME 1**", ""]
            for i in range(10):
                chat_lines.extend([
                    f"**USER [2026-02-01 10:0{i}:00]:** Tell me specifically about project stage {i} and the motel keys.",
                    "",
                    f"**AI [2026-02-01 10:0{i}:05]:** Stage {i} kept the brass motel key beneath the neon sign until midnight rain cleared the parking lot and the station radio hummed.",
                    "",
                ])
            (pdir / "ghost_pcp_01.md").write_text("\n".join(chat_lines), encoding="utf-8")

            pairs = ghosted_foundry.extract_pairs_from_pcp_volumes(pdir)
            self.assertEqual(len(pairs), 10)
            records, dpo_rows, stats = ghosted_foundry.build_chat_training_datasets(pairs, recent_percent=40.0)
            self.assertEqual(len(records), 4)
            self.assertEqual(stats["training_count"], 4)
            self.assertIn("stage 6", records[0]["conversations"][0]["value"].lower())
            self.assertGreaterEqual(len(dpo_rows), 1)
            self.assertEqual(dpo_rows[0]["rejected"], "")

            staged = ghosted_foundry.write_ghosted_stage(pdir, records, dpo_rows, mode="chat", recent_percent=40.0)
            self.assertTrue(staged["staged"])
            status = ghosted_foundry.read_ghosted_stage_status(pdir)
            self.assertTrue(status["staged"])
            self.assertEqual(status["training_count"], 4)

            # 2. Author Style Mode: multi-paragraph book -> rotated prompts + 100% verbatim prose
            author_dir = Path(tmp) / "author"
            author_dir.mkdir(parents=True)
            paragraphs = []
            for p_idx in range(18):
                paragraphs.append(
                    f"Paragraph {p_idx}: "
                    + " ".join(
                        f"rainwashed lantern glass echoed down alley {p_idx} sentence {s}"
                        for s in range(16)
                    )
                    + "."
                )
            book_text = (
                "# **DOCUMENT: Midnight Novel.pdf [2026-02-01 12:00:00]**\n\n"
                "Copyright 2026 Example Press\n\n"
                "1\n\n"
                + "\n\n".join(paragraphs)
                + "\n\n2\n"
            )
            (author_dir / "ghost_pcp_01.md").write_text(book_text, encoding="utf-8")
            docs = ghosted_foundry.extract_documents_from_pcp_volumes(author_dir)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0][0], "Midnight Novel")

            a_records, a_dpo, a_stats = ghosted_foundry.build_author_style_datasets(docs, recent_percent=100.0)
            self.assertGreaterEqual(len(a_records), 6)
            self.assertEqual(a_stats["mode"], "author")
            prompt_prefixes = {
                row["conversations"][0]["value"].split("\n\n", 1)[0]
                for row in a_records
            }
            self.assertGreaterEqual(len(prompt_prefixes), 5)
            # Verbatim author prose on gpt side, no page numbers or copyright boilerplate
            for row in a_records:
                gpt_val = row["conversations"][1]["value"]
                self.assertIn(gpt_val, docs[0][1])
                self.assertNotIn("Copyright 2026", gpt_val)
            self.assertGreaterEqual(len(a_dpo), 1)

    def test_lora_gguf_validation_tensor_shapes_and_safe_fallback(self):
        import ghost_pcp
        from gguf import GGUFWriter

        def _write_base(path: Path, arch: str, in_dim: int = 32, out_dim: int = 64, layers: int = 2):
            w = GGUFWriter(str(path), arch)
            w.add_block_count(layers)
            w.add_embedding_length(in_dim)
            w.add_head_count(4)
            w.add_head_count_kv(2)
            w.add_key_length(in_dim // 4)
            w.add_value_length(in_dim // 4)
            w.add_file_type(1)
            w.add_tensor("token_embd.weight", np.zeros((16, in_dim), dtype=np.float32))
            for i in range(layers):
                w.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((out_dim, in_dim), dtype=np.float32))
                w.add_tensor(f"blk.{i}.attn_k.weight", np.zeros((out_dim, in_dim), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

        def _write_lora(path: Path, arch: str, in_dim: int = 32, out_dim: int = 64, rank: int = 4, target_layer: int = 0):
            w = GGUFWriter(str(path), arch)
            w.add_string("general.type", "adapter")
            w.add_string("adapter.type", "lora")
            w.add_float32("adapter.lora.alpha", float(rank * 2))
            w.add_tensor(f"blk.{target_layer}.attn_q.weight.lora_a", np.zeros((rank, in_dim), dtype=np.float32))
            w.add_tensor(f"blk.{target_layer}.attn_q.weight.lora_b", np.zeros((out_dim, rank), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "ghost_models"
            ldir = mdir / "loras"
            data_dir = root / "pcp_data"
            mdir.mkdir(parents=True)
            ldir.mkdir(parents=True)
            data_dir.mkdir(parents=True)
            (data_dir / "personas" / "hero").mkdir(parents=True)

            _write_base(mdir / "gemma4-12b.gguf", "gemma4", in_dim=32, out_dim=64, layers=2)
            _write_lora(ldir / "match-gemma4-12b.gguf", "gemma4", in_dim=32, out_dim=64, rank=4)
            _write_lora(ldir / "wrong-arch-qwen2.gguf", "qwen2", in_dim=32, out_dim=64, rank=4)
            _write_lora(ldir / "wrong-shape-gemma4-e4b.gguf", "gemma4", in_dim=16, out_dim=32, rank=4)
            _write_lora(ldir / "missing-layer-gemma4.gguf", "gemma4", in_dim=32, out_dim=64, rank=4, target_layer=99)
            # Also put a LoRA inside MODEL_DIR to confirm scan_models() excludes adapters
            _write_lora(mdir / "stray-lora.gguf", "gemma4", in_dim=32, out_dim=64, rank=4)

            reg = {
                "active_persona_id": "hero",
                "personas": [
                    {
                        "id": "hero",
                        "name": "Hero",
                        "folder": "personas/hero",
                        "preferred_model": "gemma4-12b.gguf",
                        "preferred_lora": "wrong-shape-gemma4-e4b.gguf",
                        "lora_scale": 0.9,
                    }
                ],
            }
            (data_dir / "personas.json").write_text(json.dumps(reg), encoding="utf-8")

            with patch.object(ghost_pcp, "MODEL_DIR", mdir), patch.object(
                ghost_pcp, "LORA_DIR", ldir
            ), patch.object(ghost_pcp, "PCP_DATA_DIR", data_dir), patch.object(
                ghost_pcp, "_BASE_GGUF_SHAPES_CACHE", {}
            ), patch.object(ghost_pcp, "STATE", ghost_pcp.EngineState()):
                models = ghost_pcp.scan_models()
                self.assertEqual([m["id"] for m in models], ["gemma4-12b.gguf"])
                loras = ghost_pcp.scan_loras()
                self.assertEqual(len(loras), 4)

                ok = ghost_pcp.validate_lora_compatibility("gemma4-12b.gguf", "match-gemma4-12b.gguf")
                self.assertTrue(ok["compatible"])
                self.assertEqual(ok["lora_rank"], 4)

                bad_arch = ghost_pcp.validate_lora_compatibility("gemma4-12b.gguf", "wrong-arch-qwen2.gguf")
                self.assertFalse(bad_arch["compatible"])
                self.assertIn("architecture", bad_arch["reason"].lower())

                bad_shape = ghost_pcp.validate_lora_compatibility("gemma4-12b.gguf", "wrong-shape-gemma4-e4b.gguf")
                self.assertFalse(bad_shape["compatible"])
                self.assertIn("dimension mismatch", bad_shape["reason"].lower())

                bad_layer = ghost_pcp.validate_lora_compatibility("gemma4-12b.gguf", "missing-layer-gemma4.gguf")
                self.assertFalse(bad_layer["compatible"])
                self.assertIn("does not exist", bad_layer["reason"].lower())

                class FakeLoadedLlama:
                    def __init__(self, **kwargs):
                        self.kwargs = kwargs
                        self.metadata = {"general.architecture": "gemma4"}
                        self.chat_format = None
                        self.chat_handler = None
                        self._chat_handlers = {}
                        self._init_sampler = lambda *a, **k: None

                # 1. Pre-load shape mismatch skips LoRA, clears persona preferred_lora, and boots base cleanly
                with patch.object(ghost_pcp, "Llama", FakeLoadedLlama):
                    res = ghost_pcp.load_model(
                        "gemma4-12b.gguf",
                        2048,
                        lora_model="wrong-shape-gemma4-e4b.gguf",
                        lora_scale=0.9,
                        persona_id="hero",
                    )
                    self.assertTrue(res["lora_fallback"])
                    self.assertIsNone(res["lora_model"])
                    self.assertIn("Skipped incompatible LoRA", res["lora_warning"])
                    self.assertIsNone(ghost_pcp.STATE.loaded_lora)
                    saved_reg = json.loads((data_dir / "personas.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved_reg["personas"][0]["preferred_lora"], "")
                    ghost_pcp.unload_current_model()

                # 2. Runtime Llama() init error with compatible LoRA falls back without lora_path and clears preferred_lora
                ghost_pcp._update_persona_entry("hero", {"preferred_lora": "match-gemma4-12b.gguf"})
                calls = []

                class FlakyLoraLlama(FakeLoadedLlama):
                    def __init__(self, **kwargs):
                        calls.append(dict(kwargs))
                        if "lora_path" in kwargs:
                            raise RuntimeError("Failed to set LoRA adapter")
                        super().__init__(**kwargs)

                with patch.object(ghost_pcp, "Llama", FlakyLoraLlama):
                    res2 = ghost_pcp.load_model(
                        "gemma4-12b.gguf",
                        2048,
                        lora_model="match-gemma4-12b.gguf",
                        lora_scale=0.75,
                        persona_id="hero",
                    )
                    self.assertTrue(res2["lora_fallback"])
                    self.assertIsNone(ghost_pcp.STATE.loaded_lora)
                    self.assertEqual(len(calls), 2)
                    self.assertIn("lora_path", calls[0])
                    self.assertNotIn("lora_path", calls[1])
                    saved_reg2 = json.loads((data_dir / "personas.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved_reg2["personas"][0]["preferred_lora"], "")
                    ghost_pcp.unload_current_model()

                # 3. Clean compatible LoRA mount passes lora_path + lora_scale
                with patch.object(ghost_pcp, "Llama", FakeLoadedLlama):
                    res3 = ghost_pcp.load_model(
                        "gemma4-12b.gguf",
                        2048,
                        lora_model="match-gemma4-12b.gguf",
                        lora_scale=0.8,
                        persona_id="hero",
                    )
                    self.assertFalse(res3["lora_fallback"])
                    self.assertEqual(ghost_pcp.STATE.loaded_lora, "match-gemma4-12b.gguf")
                    self.assertAlmostEqual(ghost_pcp.STATE.loaded_lora_scale, 0.8, places=3)
                    self.assertEqual(ghost_pcp.STATE.llm.kwargs["lora_path"], str(ldir / "match-gemma4-12b.gguf"))
                    self.assertAlmostEqual(ghost_pcp.STATE.llm.kwargs["lora_scale"], 0.8, places=3)
                    ghost_pcp.unload_current_model()

    def test_ghosted_foundry_api_endpoints(self):
        import ghost_pcp
        from gguf import GGUFWriter

        def _write_min_gguf(path: Path, is_lora: bool = False, is_mmproj: bool = False):
            w = GGUFWriter(str(path), "clip" if is_mmproj else "gemma4")
            if is_lora:
                w.add_string("general.type", "adapter")
                w.add_string("adapter.type", "lora")
                w.add_float32("adapter.lora.alpha", 8.0)
                w.add_tensor("blk.0.attn_q.weight.lora_a", np.zeros((4, 16), dtype=np.float32))
                w.add_tensor("blk.0.attn_q.weight.lora_b", np.zeros((16, 4), dtype=np.float32))
            elif is_mmproj:
                w.add_string("clip.projector_type", "mlp")
                w.add_tensor("v.patch_embd.weight", np.zeros((4, 4), dtype=np.float32))
            else:
                w.add_block_count(1)
                w.add_embedding_length(16)
                w.add_head_count(2)
                w.add_head_count_kv(2)
                w.add_key_length(8)
                w.add_value_length(8)
                w.add_tensor("blk.0.attn_q.weight", np.zeros((16, 16), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "ghost_models"
            ldir = mdir / "loras"
            data_dir = root / "pcp_data"
            downloads_dir = root / "downloads"
            mdir.mkdir(parents=True)
            ldir.mkdir(parents=True)
            data_dir.mkdir(parents=True)
            downloads_dir.mkdir(parents=True)
            settings_path = root / "settings.json"

            _write_min_gguf(downloads_dir / "author-base.gguf", is_lora=False)
            _write_min_gguf(downloads_dir / "author-style-lora.gguf", is_lora=True)
            _write_min_gguf(downloads_dir / "vision-mmproj.gguf", is_mmproj=True)

            with patch.object(ghost_pcp, "MODEL_DIR", mdir), patch.object(
                ghost_pcp, "LORA_DIR", ldir
            ), patch.object(ghost_pcp, "PCP_DATA_DIR", data_dir), patch.object(
                ghost_pcp, "SETTINGS_PATH", settings_path
            ), patch.object(ghost_pcp, "PAIRING_TOKEN_PATH", data_dir / ".pairing_token"), patch.object(
                ghost_pcp, "PCP_INDEX", None
            ), patch.object(
                ghost_pcp, "_BASE_GGUF_SHAPES_CACHE", {}
            ), patch.object(
                ghost_pcp, "STATE", ghost_pcp.EngineState()
            ), patch.object(
                ghost_pcp, "PCPIndex", lambda d, **kw: PCPIndex(d, cache_dir=d, model=FakeEmbedder(), cache_only=kw.get("cache_only", False))
            ), TestClient(ghost_pcp.app) as client:
                # 1. Author prose upload via /v1/ghosted/prepare-upload (auto -> author mode)
                novel = "\n\n".join(
                    f"Chapter line {i}: " + " ".join(f"lantern harbor fog signal {i} word {j}" for j in range(18)) + "."
                    for i in range(10)
                )
                up_resp = client.post(
                    "/v1/ghosted/prepare-upload",
                    data={"persona_name": "AuthorGhost", "mode": "auto", "recent_percent": "40"},
                    files=[("files", ("novel.txt", novel.encode("utf-8"), "text/plain"))],
                )
                self.assertEqual(up_resp.status_code, 200)
                up_body = up_resp.json()
                self.assertEqual(up_body["stage"]["mode"], "author")
                self.assertGreaterEqual(up_body["stage"]["training_count"], 4)
                pid = up_body["persona"]["id"]

                # 2. /v1/ghosted/status reflects staged dataset
                st_resp = client.get("/v1/ghosted/status", params={"persona_id": pid})
                self.assertEqual(st_resp.status_code, 200)
                st_body = st_resp.json()
                self.assertTrue(st_body["stage"]["staged"])
                self.assertIn("recommended_door", st_body["hardware"])

                # 3. Install full base model and LoRA locally (auto-routes + binds)
                inst_base = client.post(
                    "/v1/ghosted/install-brain-local",
                    json={"path": str(downloads_dir / "author-base.gguf"), "persona_id": pid, "bind_to_persona": True},
                )
                self.assertEqual(inst_base.status_code, 200)
                self.assertEqual(inst_base.json()["kind"], "model")
                self.assertTrue((mdir / "author-base.gguf").is_file())

                inst_lora = client.post(
                    "/v1/ghosted/install-brain-local",
                    json={
                        "path": str(downloads_dir / "author-style-lora.gguf"),
                        "persona_id": pid,
                        "bind_to_persona": True,
                        "lora_scale": 0.9,
                    },
                )
                self.assertEqual(inst_lora.status_code, 200)
                self.assertEqual(inst_lora.json()["kind"], "lora")
                self.assertTrue(inst_lora.json()["compatibility"]["compatible"])
                self.assertTrue((ldir / "author-style-lora.gguf").is_file())

                # mmproj rejected with helpful 400
                inst_mmproj = client.post(
                    "/v1/ghosted/install-brain-local",
                    json={"path": str(downloads_dir / "vision-mmproj.gguf"), "persona_id": pid},
                )
                self.assertEqual(inst_mmproj.status_code, 400)

                # 4. /v1/loras & /v1/models list installed LoRA
                loras_resp = client.get("/v1/loras")
                self.assertEqual(loras_resp.status_code, 200)
                self.assertEqual([l["id"] for l in loras_resp.json()["data"]], ["author-style-lora.gguf"])
                models_resp = client.get("/v1/models")
                self.assertEqual(models_resp.status_code, 200)
                self.assertEqual([m["id"] for m in models_resp.json()["data"]], ["author-base.gguf"])
                self.assertEqual([l["id"] for l in models_resp.json()["loras"]], ["author-style-lora.gguf"])

                # 5. Re-slice chat persona via /v1/ghosted/prepare-persona
                chat_export = json.dumps([
                    {
                        "title": "Chat",
                        "mapping": {
                            "r": {"id": "r", "parent": None, "children": ["u1"]},
                            "u1": {"id": "u1", "parent": "r", "children": ["a1"], "message": {"author": {"role": "user"}, "content": {"content_type": "text", "parts": ["Remember the old radio tower on Ridge 4?"]}}},
                            "a1": {"id": "a1", "parent": "u1", "children": [], "message": {"author": {"role": "assistant"}, "content": {"content_type": "text", "parts": ["Yeah, the copper repeater on Ridge 4 still hums whenever storm clouds roll over the valley."]}}},
                        },
                    }
                ]).encode("utf-8")
                chat_up = client.post(
                    "/v1/ghosted/prepare-upload",
                    data={"persona_name": "ChatGhost", "mode": "chat", "recent_percent": "100"},
                    files=[("files", ("conversations.json", chat_export, "application/json"))],
                )
                self.assertEqual(chat_up.status_code, 200)
                chat_pid = chat_up.json()["persona"]["id"]
                prep_resp = client.post(
                    "/v1/ghosted/prepare-persona",
                    json={"persona_id": chat_pid, "mode": "chat", "recent_percent": 100.0},
                )
                self.assertEqual(prep_resp.status_code, 200)
                self.assertEqual(prep_resp.json()["stage"]["mode"], "chat")
                self.assertEqual(prep_resp.json()["stage"]["training_count"], 1)

    def test_v2_ui_foundry_lora_and_packaging_guards(self):
        self.assertTrue((ROOT / "assets" / "ghostie.png").is_file())
        html_src = (ROOT / "ghost_pcp.html").read_text(encoding="utf-8")
        for marker in (
            'id="nav-ghosted-button"',
            "/assets/ghostie.png",
            'id="persona-ghosted-shortcut-btn"',
            'id="ghosted-modal"',
            'id="lora-select"',
            'id="lora-scale-slider"',
            'id="edit-persona-lora"',
            'id="profile-lora-select"',
            "1 to 4 minutes",
            "renderGhostedPathControl",
            "if (isLocalClient)",
        ):
            self.assertIn(marker, html_src, f"Missing UI marker: {marker}")

        build_src = (ROOT / "build_pcp.py").read_text(encoding="utf-8")
        self.assertIn("ghostie.png", build_src)
        self.assertIn('"ghosted_foundry"', build_src)

        pkg_src = (ROOT / "package_release.py").read_text(encoding="utf-8")
        self.assertIn('"ghosted_foundry.py"', pkg_src)
        self.assertIn("ghostie.png", pkg_src)
        self.assertIn("GHostPCP-v2.0.0-win64.zip", pkg_src)


if __name__ == "__main__":
    unittest.main()
