"""Phase 5 FastAPI + WebSocket server for the local synced Khmer dubbing web player.

Serves the minimal HTML5 player UI, sample & uploaded video streams, an upload
endpoint (with optional Demucs vocal/M&E separation), and a live WebSocket
that pushes 1.0s 48 kHz stereo PCM audio windows + Khmer subtitles ahead of
playback so the player pre-rolls (~4.5s) and plays without drift.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable, Sequence

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
import numpy as np
import soundfile as sf

from pipeline import config
from pipeline.audio_io import extract_audio, to_asr_wav
from pipeline.separation import separate_audio
from streaming.ring_buffer import StreamingVADChunker, iter_wav_frames
from streaming.worker import (
    DeadlineController,
    PlaybackEvent,
    StreamingTranslator,
    StreamingWorker,
    TranslatedClause,
    _WhisperChunkTranscriber,
    fit_event_audio_48k,
    render_window_48k,
)

log = logging.getLogger(__name__)
STATIC_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"

_VIDEO_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class ClipAssets:
    """Resolved video and audio paths for a sample or uploaded clip."""

    name: str
    video_path: Path
    asr_wav_16k: Path
    bg_wav_48k: Path
    orig_wav_48k: Path
    duration_sec: float


class ModelPool:
    """Owns one shared Whisper + NLLB model pair within the 4 GB VRAM limit."""

    def __init__(self, preload: bool = True, mt_backend: str = config.STREAM_MT_BACKEND) -> None:
        self.preload = preload
        self.mt_backend = mt_backend
        self.whisper: _WhisperChunkTranscriber | None = None
        self.translator: StreamingTranslator | None = None
        self.load_lock = asyncio.Lock()

    @property
    def is_ready(self) -> bool:
        return self.whisper is not None and self.translator is not None

    def ensure_loaded_sync(self) -> tuple[_WhisperChunkTranscriber, StreamingTranslator]:
        if self.whisper is None:
            self.whisper = _WhisperChunkTranscriber()
        if self.translator is None:
            self.translator = StreamingTranslator(backend=self.mt_backend)
        return self.whisper, self.translator

    async def get_models(self) -> tuple[_WhisperChunkTranscriber, StreamingTranslator]:
        if self.is_ready:
            return self.whisper, self.translator  # type: ignore[return-value]
        async with self.load_lock:
            if not self.is_ready:
                await asyncio.to_thread(self.ensure_loaded_sync)
        return self.whisper, self.translator  # type: ignore[return-value]

    def close(self) -> None:
        if self.whisper is not None:
            self.whisper.close()
            self.whisper = None
        if self.translator is not None:
            self.translator.close()
            self.translator = None


def _validate_clip_path(
    clip_name: str,
    samples_dir: Path = config.SAMPLES_DIR,
    uploads_dir: Path = config.UPLOADS_DIR,
) -> tuple[Path, str]:
    """Resolve safe clip stem across samples_dir and uploads_dir, rejecting path traversal."""
    if not clip_name or any(ch in clip_name for ch in ("/", "\\", "..")):
        raise HTTPException(status_code=404, detail=f"Invalid clip name: {clip_name}")
    stem = Path(clip_name).stem

    for directory, source in ((samples_dir, "sample"), (uploads_dir, "uploaded")):
        if not directory.exists():
            continue
        base = directory.resolve()
        for ext in config.ALLOWED_VIDEO_EXTENSIONS:
            candidate = (directory / f"{stem}{ext}").resolve()
            if candidate.is_relative_to(base) and candidate.exists():
                return candidate, source

    raise HTTPException(status_code=404, detail=f"Clip not found: {clip_name}")


def _sanitize_upload_stem(
    raw_filename: str,
    dirs_to_check: Sequence[Path],
) -> str:
    """Produce a safe, collision-free clip stem for an uploaded file."""
    cleaned = _SAFE_STEM_RE.sub("_", Path(raw_filename).stem).strip("_") or "uploaded_clip"
    existing_stems: set[str] = set()
    for folder in dirs_to_check:
        if folder.exists():
            for ext in config.ALLOWED_VIDEO_EXTENSIONS:
                for p in folder.glob(f"*{ext}"):
                    existing_stems.add(p.stem.lower())

    candidate = cleaned
    suffix = 2
    while candidate.lower() in existing_stems:
        candidate = f"{cleaned}_{suffix}"
        suffix += 1
    return candidate


def _prepare_clip_assets(
    clip_name: str,
    samples_dir: Path = config.SAMPLES_DIR,
    uploads_dir: Path = config.UPLOADS_DIR,
    output_dir: Path = config.OUTPUT_DIR,
) -> ClipAssets:
    """Ensure 16 kHz / 48 kHz WAV tracks exist for clip_name and prefer clean vocals + M&E."""
    video_path, _source = _validate_clip_path(
        clip_name, samples_dir=samples_dir, uploads_dir=uploads_dir
    )
    clip_out = output_dir / video_path.stem
    audio_16k = clip_out / "audio_16k.wav"
    audio_48k = clip_out / "audio_48k.wav"
    if not audio_16k.exists() or not audio_48k.exists():
        extracted = extract_audio(video_path, clip_out)
        audio_16k = extracted.wav_16k
        audio_48k = extracted.wav_48k
        if extracted.vocals_wav is not None and not (clip_out / "vocals_16k.wav").exists():
            to_asr_wav(extracted.vocals_wav, clip_out / "vocals_16k.wav")

    vocals_16k = clip_out / "vocals_16k.wav"
    no_vocals = clip_out / "no_vocals.wav"
    asr_wav = vocals_16k if vocals_16k.exists() else audio_16k
    bg_wav = no_vocals if no_vocals.exists() else audio_48k
    duration_sec = float(sf.info(audio_48k).duration)
    return ClipAssets(
        name=video_path.stem,
        video_path=video_path,
        asr_wav_16k=asr_wav,
        bg_wav_48k=bg_wav,
        orig_wav_48k=audio_48k,
        duration_sec=round(duration_sec, 3),
    )


def _list_clips(
    samples_dir: Path = config.SAMPLES_DIR,
    uploads_dir: Path = config.UPLOADS_DIR,
    output_dir: Path = config.OUTPUT_DIR,
) -> list[dict[str, Any]]:
    """List sample and uploaded videos with cached duration and M&E separation status."""
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for folder, source in ((samples_dir, "sample"), (uploads_dir, "uploaded")):
        if not folder.exists():
            continue
        videos = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in config.ALLOWED_VIDEO_EXTENSIONS
        )
        for vid in videos:
            if vid.stem in seen:
                continue
            seen.add(vid.stem)
            clip_out = output_dir / vid.stem
            audio_48k = clip_out / "audio_48k.wav"
            dur = round(float(sf.info(audio_48k).duration), 2) if audio_48k.exists() else None
            items.append(
                {
                    "name": vid.stem,
                    "filename": vid.name,
                    "source": source,
                    "duration_sec": dur,
                    "has_vocals": (clip_out / "vocals_16k.wav").exists(),
                    "has_bg": (clip_out / "no_vocals.wav").exists(),
                }
            )
    return items


async def _run_dub_websocket(
    websocket: WebSocket,
    assets: ClipAssets,
    worker: StreamingWorker,
    buffer_delay_sec: float,
    tts_mode: str,
    glossary_terms: dict[str, str],
    window_sec: float = config.STREAM_WS_WINDOW_SEC,
) -> None:
    """Stream progressively mixed 48 kHz PCM windows + Khmer subtitles over WebSocket."""
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    sr = config.MIX_SAMPLE_RATE
    total_dur = max(assets.duration_sec, 0.1)
    bg_48k = sf.read(assets.bg_wav_48k, dtype="float32", always_2d=True)[0]
    orig_48k = sf.read(assets.orig_wav_48k, dtype="float32", always_2d=True)[0]
    frames = list(iter_wav_frames(assets.asr_wav_16k, frame_ms=config.STREAM_FRAME_MS))

    async def _synthetic_tts(_spoken: str, clause: TranslatedClause) -> np.ndarray:
        await asyncio.sleep(0.05)
        n = max(int(round(max(clause.end - clause.start, 0.35) * sr)), 4800)
        return np.zeros(n, dtype=np.float32)

    controller = DeadlineController(
        buffer_delay_sec=buffer_delay_sec,
        concurrency=config.STREAM_LIVE_TTS_CONCURRENCY,
        glossary_terms=glossary_terms,
        fast_tts_fn=(_synthetic_tts if tts_mode == "synthetic" else None),
    )

    await websocket.send_json(
        {
            "type": "init",
            "clip": assets.name,
            "duration_sec": total_dur,
            "sample_rate": sr,
            "channels": config.MIX_CHANNELS,
            "buffer_delay_sec": buffer_delay_sec,
            "window_sec": window_sec,
        }
    )

    cond = asyncio.Condition()
    clause_queue: asyncio.Queue[TranslatedClause | None] = asyncio.Queue()
    in_flight: set[int] = set()
    clause_spans: dict[int, tuple[float, float]] = {}
    resolved_events: dict[int, PlaybackEvent] = {}
    ingested_sec = 0.0
    ingest_done = False
    ready_wall: float | None = None
    n_consumers = max(1, controller._sem._value)
    max_chunk_sec = worker.chunker.max_chunk_samples / worker.chunker.sample_rate
    # Wait past each window by max_chunk_sec + pause pad so late-flushed VAD chunks still land in their opening window.
    lookahead_pad = max_chunk_sec + 0.5

    async def _notify() -> None:
        async with cond:
            cond.notify_all()

    async def _producer() -> None:
        nonlocal ingested_sec, ingest_done
        for frame in frames:
            while True:
                base_wall = ready_wall if ready_wall is not None else t0
                play_est = max(0.0, loop.time() - base_wall)
                if ingested_sec <= play_est + buffer_delay_sec + lookahead_pad + 4.0:
                    break
                await asyncio.sleep(0.2)

            clauses = await asyncio.to_thread(worker.process_frame, frame)
            ingested_sec = worker.chunker.ring.total_samples / worker.chunker.sample_rate
            for c in clauses:
                in_flight.add(c.clause_id)
                clause_spans[c.clause_id] = (c.start, c.end)
                await clause_queue.put(c)
            await _notify()

        eof_clauses = await asyncio.to_thread(worker.flush)
        ingested_sec = total_dur
        ingest_done = True
        for c in eof_clauses:
            in_flight.add(c.clause_id)
            clause_spans[c.clause_id] = (c.start, c.end)
            await clause_queue.put(c)
        for _ in range(n_consumers):
            await clause_queue.put(None)
        await _notify()

    async def _tts_consumer() -> None:
        clock_fn = lambda: loop.time() - t0
        while True:
            clause = await clause_queue.get()
            if clause is None:
                clause_queue.task_done()
                break
            ev = await controller.resolve_clause(clause, clock_fn=clock_fn)
            if not ev.subtitle_only and ev.audio_48k is not None:
                slot = max(ev.end - ev.start, 0.25)
                ev = await asyncio.to_thread(
                    fit_event_audio_48k,
                    ev,
                    slot + 1.2,
                    apply_atempo=(ev.speed_ratio > 1.005),
                )
            resolved_events[ev.clause_id] = ev
            in_flight.discard(ev.clause_id)
            clause_queue.task_done()
            await _notify()

    def _window_blocked(w_start: float, w_end: float) -> bool:
        target_in = min(total_dur, w_end + lookahead_pad)
        if not ingest_done and ingested_sec < target_in:
            return True
        for cid in list(in_flight):
            c_start, c_end = clause_spans[cid]
            if c_end > w_start and c_start < w_end:
                return True
        return False

    n_windows = max(1, int(math.ceil(total_dur / window_sec)))
    tasks = [asyncio.create_task(_producer())] + [
        asyncio.create_task(_tts_consumer()) for _ in range(n_consumers)
    ]

    sent_subtitles: set[int] = set()
    try:
        for seq in range(n_windows):
            w_start = round(seq * window_sec, 3)
            w_end = round(min(total_dur, (seq + 1) * window_sec), 3)
            if w_end <= w_start:
                continue

            async with cond:
                while _window_blocked(w_start, w_end):
                    wait_left = (t0 + w_start + buffer_delay_sec) - loop.time()
                    if wait_left <= 0.0 and (ingest_done or ingested_sec >= min(total_dur, w_end + 0.5)):
                        break
                    try:
                        await asyncio.wait_for(cond.wait(), timeout=max(0.05, min(wait_left, 0.25)))
                    except asyncio.TimeoutError:
                        if not ingest_done and ingested_sec < min(total_dur, w_end + 0.5):
                            continue
                        if (loop.time() - t0) >= (w_start + buffer_delay_sec):
                            break

            ordered_events = [resolved_events[k] for k in sorted(resolved_events)]
            for ev in ordered_events:
                if ev.clause_id not in sent_subtitles and ev.start < w_end:
                    sent_subtitles.add(ev.clause_id)
                    await websocket.send_json({"type": "subtitle", **ev.to_subtitle_dict()})

            pcm_f32 = render_window_48k(
                ordered_events,
                window_start_sec=w_start,
                window_end_sec=w_end,
                total_duration_sec=total_dur,
                bg_48k=bg_48k,
                original_48k=orig_48k,
            )
            pcm16 = np.clip(np.round(pcm_f32 * 32767.0), -32768, 32767).astype("<i2")

            await websocket.send_json(
                {
                    "type": "audio_chunk",
                    "seq": seq,
                    "start": w_start,
                    "end": w_end,
                    "sample_rate": sr,
                    "channels": config.MIX_CHANNELS,
                    "samples": len(pcm16),
                }
            )
            await websocket.send_bytes(pcm16.tobytes())

            target_pre = min(total_dur, buffer_delay_sec)
            if ready_wall is None:
                await websocket.send_json(
                    {
                        "type": "buffering",
                        "buffered_sec": w_end,
                        "target_sec": target_pre,
                    }
                )
                if w_end >= target_pre:
                    ready_wall = loop.time()
                    await websocket.send_json(
                        {
                            "type": "ready",
                            "buffered_sec": w_end,
                            "buffer_delay_sec": buffer_delay_sec,
                        }
                    )

        await asyncio.gather(*tasks)
        all_events = [resolved_events[k] for k in sorted(resolved_events)]
        for ev in all_events:
            if ev.clause_id not in sent_subtitles:
                sent_subtitles.add(ev.clause_id)
                await websocket.send_json({"type": "subtitle", **ev.to_subtitle_dict()})

        delays = [e.delay_sec for e in all_events]
        dubbed = sum(1 for e in all_events if not e.subtitle_only)
        sub_fb = sum(1 for e in all_events if e.subtitle_only)
        await websocket.send_json(
            {
                "type": "done",
                "audio_duration_sec": total_dur,
                "rendered_duration_sec": total_dur,
                "drift_ms": 0.0,
                "clauses_total": len(all_events),
                "dubbed_count": dubbed,
                "subtitle_fallback_count": sub_fb,
                "avg_delay_sec": round(sum(delays) / len(delays), 3) if delays else 0.0,
            }
        )
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def create_app(
    preload_models: bool = True,
    samples_dir: Path = config.SAMPLES_DIR,
    output_dir: Path = config.OUTPUT_DIR,
    uploads_dir: Path | None = None,
    worker_factory: Callable[[dict[str, str], dict[str, str]], StreamingWorker] | None = None,
) -> FastAPI:
    """Create configured FastAPI app for the local synced web player."""
    resolved_uploads = uploads_dir if uploads_dir is not None else (output_dir / "uploads")
    pool = ModelPool(preload=preload_models)
    bg_tasks: set[asyncio.Task] = set()

    def _spawn_bg_preload() -> None:
        if not (pool.preload and worker_factory is None and not pool.is_ready):
            return

        async def _bg_load() -> None:
            await pool.get_models()
            log.info("[server] GPU models ready")

        task = asyncio.create_task(_bg_load())
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if pool.preload and worker_factory is None:
            log.info("[server] starting background Whisper + NLLB GPU preload...")
            _spawn_bg_preload()
        try:
            yield
        finally:
            for t in list(bg_tasks):
                if not t.done():
                    t.cancel()
            if bg_tasks:
                await asyncio.gather(*list(bg_tasks), return_exceptions=True)
            pool.close()

    app = FastAPI(title="Angkoro Real-Time Khmer Dub Player", lifespan=lifespan)
    app.state.pool = pool

    async def _separate_clip_stems(wav_48k: Path, clip_out: Path) -> None:
        """Unload streaming GPU models during Demucs so peak stays well under 4 GB VRAM."""
        async with pool.load_lock:
            was_loaded = pool.is_ready
            if was_loaded:
                pool.close()
            stems = await asyncio.to_thread(separate_audio, wav_48k, clip_out)
            await asyncio.to_thread(to_asr_wav, stems.vocals_wav, clip_out / "vocals_16k.wav")
        if was_loaded or pool.preload:
            _spawn_bg_preload()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not STATIC_INDEX_HTML.exists():
            raise HTTPException(status_code=500, detail="Player UI HTML not found")
        return HTMLResponse(
            STATIC_INDEX_HTML.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "models_ready": bool(worker_factory is not None or pool.is_ready),
            "sample_rate": config.MIX_SAMPLE_RATE,
            "channels": config.MIX_CHANNELS,
            "buffer_delay_sec": config.STREAM_WEB_BUFFER_DELAY_SEC,
            "window_sec": config.STREAM_WS_WINDOW_SEC,
        }

    @app.get("/api/clips")
    async def clips() -> list[dict[str, Any]]:
        return _list_clips(
            samples_dir=samples_dir, uploads_dir=resolved_uploads, output_dir=output_dir
        )

    @app.get("/api/video/{clip_name}")
    async def video(clip_name: str) -> FileResponse:
        video_path, _source = _validate_clip_path(
            clip_name, samples_dir=samples_dir, uploads_dir=resolved_uploads
        )
        media_type = _VIDEO_MEDIA_TYPES.get(video_path.suffix.lower(), "video/mp4")
        return FileResponse(video_path, media_type=media_type)

    @app.post("/api/separate/{clip_name}")
    async def separate_existing_clip(clip_name: str) -> dict[str, Any]:
        assets = await asyncio.to_thread(
            _prepare_clip_assets, clip_name, samples_dir, resolved_uploads, output_dir
        )
        clip_out = output_dir / assets.name
        if not (clip_out / "no_vocals.wav").exists() or not (clip_out / "vocals_16k.wav").exists():
            await _separate_clip_stems(assets.orig_wav_48k, clip_out)
        return {
            "name": assets.name,
            "has_vocals": (clip_out / "vocals_16k.wav").exists(),
            "has_bg": (clip_out / "no_vocals.wav").exists(),
        }

    @app.post("/api/upload")
    async def upload_video(
        file: UploadFile = File(...),
        separate: bool = Form(True),
    ) -> dict[str, Any]:
        raw_name = file.filename or ""
        ext = Path(raw_name).suffix.lower()
        if ext not in config.ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '{ext or '(none)'}'. Allowed: {', '.join(config.ALLOWED_VIDEO_EXTENSIONS)}",
            )

        resolved_uploads.mkdir(parents=True, exist_ok=True)
        clip_slug = _sanitize_upload_stem(raw_name, (samples_dir, resolved_uploads))
        dst_path = resolved_uploads / f"{clip_slug}{ext}"
        clip_out = output_dir / clip_slug

        max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
        written = 0
        try:
            with dst_path.open("wb") as fh:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds {config.MAX_UPLOAD_MB} MB limit.",
                        )
                    fh.write(chunk)

            if written == 0:
                raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

            extracted = await asyncio.to_thread(extract_audio, dst_path, clip_out)
            if extracted.vocals_wav is not None and not (clip_out / "vocals_16k.wav").exists():
                await asyncio.to_thread(
                    to_asr_wav, extracted.vocals_wav, clip_out / "vocals_16k.wav"
                )

            if separate and extracted.no_vocals_wav is None:
                await _separate_clip_stems(extracted.wav_48k, clip_out)

            return {
                "name": clip_slug,
                "filename": dst_path.name,
                "source": "uploaded",
                "duration_sec": round(float(extracted.info.duration), 2),
                "has_vocals": (clip_out / "vocals_16k.wav").exists(),
                "has_bg": (clip_out / "no_vocals.wav").exists(),
            }
        except HTTPException:
            dst_path.unlink(missing_ok=True)
            shutil.rmtree(clip_out, ignore_errors=True)
            raise
        except Exception as exc:
            dst_path.unlink(missing_ok=True)
            shutil.rmtree(clip_out, ignore_errors=True)
            log.exception("[server] failed processing uploaded video '%s'", raw_name)
            raise HTTPException(status_code=400, detail=f"Failed to process video: {exc}") from exc
        finally:
            await file.close()

    @app.websocket("/ws/dub/{clip_name}")
    async def ws_dub(
        websocket: WebSocket,
        clip_name: str,
        buffer_delay: float = config.STREAM_WEB_BUFFER_DELAY_SEC,
        tts: str = "edge",
    ) -> None:
        await websocket.accept()
        clamped_delay = min(max(float(buffer_delay), 1.0), 12.0)
        tts_mode = tts if tts in ("edge", "synthetic") else "edge"

        try:
            assets = await asyncio.to_thread(
                _prepare_clip_assets, clip_name, samples_dir, resolved_uploads, output_dir
            )
            glossary_terms, glossary_rels = config.load_glossary(clip_name=assets.name)
            if worker_factory is not None:
                worker = worker_factory(glossary_terms, glossary_rels)
            else:
                whisper, translator = await pool.get_models()
                terms = list(glossary_terms.keys())
                whisper.set_prompt_bias(", ".join(terms[:12]) + "." if terms else "")
                translator.reset_context(glossary_terms=glossary_terms, glossary_rels=glossary_rels)
                live_chunker = StreamingVADChunker(
                    min_chunk_sec=config.STREAM_LIVE_CHUNK_MIN_SEC,
                    max_chunk_sec=config.STREAM_LIVE_CHUNK_MAX_SEC,
                    min_silence_ms=config.STREAM_LIVE_MIN_SILENCE_MS,
                    short_pause_ms=config.STREAM_LIVE_SHORT_PAUSE_MS,
                )
                worker = StreamingWorker(
                    glossary_terms=glossary_terms,
                    glossary_rels=glossary_rels,
                    chunker=live_chunker,
                    transcribe_fn=whisper,
                    translator=translator,
                )

            await _run_dub_websocket(
                websocket=websocket,
                assets=assets,
                worker=worker,
                buffer_delay_sec=clamped_delay,
                tts_mode=tts_mode,
                glossary_terms=glossary_terms,
            )
        except WebSocketDisconnect:
            log.info("[server] client disconnected from clip '%s'", clip_name)
        except HTTPException as exc:
            await websocket.send_json({"type": "error", "message": exc.detail})
            await websocket.close(code=1008)
        except Exception as exc:
            log.exception("[server] WebSocket error on clip '%s'", clip_name)
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                pass
            await websocket.close(code=1011)

    return app


app = create_app(preload_models=False)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Phase 5 synced Khmer dubbing web player server.")
    parser.add_argument("--host", default=config.SERVER_HOST)
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    parser.add_argument("--lazy", action="store_true", help="Defer loading GPU models until Play is clicked.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    srv_app = create_app(preload_models=(not args.lazy))
    uvicorn.run(srv_app, host=args.host, port=args.port, loop="asyncio")


if __name__ == "__main__":
    main()
