"""The demo web app (#23): ``metadata-assistant serve``.

One page with three views:

* Extract: replay a saved gold run (no API call), or upload a document and run the
  pipeline live, watching each gate, routing decision, tool call and the review.
* Guardrails: sample files that each meet one check (``samples.py``).
* Trace: any run's audit trace as a timeline.

The server binds to localhost by default. Uploads and live runs go under
``runs/web/`` (gitignored), since their traces quote the document.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from metadata_assistant import __version__
from metadata_assistant.config import AgentConfig, DocumentLimits
from metadata_assistant.domains import load_packs
from metadata_assistant.policy import Classification
from metadata_assistant.web import runner
from metadata_assistant.web.samples import SAMPLES, sample_list, write_samples

STATIC = Path(__file__).parent / "static"
DEFAULT_REPLAYS = Path("runs/eval-traced")
DEFAULT_WORK = Path("runs/web")
CHUNK = 1024 * 1024


def create_app(
    replays: Path | None = None, work: Path | None = None, background: bool = True
) -> FastAPI:
    """``replays``: a saved ``evaluate`` folder to replay (default ``runs/eval-traced``, or
    ``METADATA_ASSISTANT_DEMO_RUNS``). ``work``: where uploads and live runs go.
    ``background=False`` runs each extraction before the request returns (for tests)."""
    replays = replays or Path(os.environ.get("METADATA_ASSISTANT_DEMO_RUNS", DEFAULT_REPLAYS))
    work = work or Path(os.environ.get("METADATA_ASSISTANT_WEB_DIR", DEFAULT_WORK))
    samples = write_samples(work / "samples")
    runs = runner.Runs(work / "live")
    sample_names = {s.name for s in SAMPLES}

    app = FastAPI(title="Metadata Assistant demo", version=__version__)
    app.state.runs = runs

    def find_run(run_id: str) -> runner.LiveRun:
        run = runs.get(run_id)
        if run is None:
            raise HTTPException(404, f"no run {run_id}")
        return run

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        packs = load_packs()
        return {
            "version": __version__,
            "live": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "model": os.environ.get("METADATA_ASSISTANT_MODEL") or AgentConfig().model,
            "domains": {
                name: [
                    {"name": f.name, "required": f.required, "description": f.description}
                    for f in pack.fields
                ]
                for name, pack in sorted(packs.items())
            },
            "classifications": [str(c) for c in Classification],
            "replays_folder": str(replays),
        }

    # ---- replays ------------------------------------------------------------------------

    @app.get("/api/replays")
    def replay_list() -> list[dict[str, Any]]:
        return runner.list_replays(replays)

    @app.get("/api/replays/{gold_id}")
    def replay(gold_id: str) -> dict[str, Any]:
        found = runner.load_replay(replays, gold_id)
        if found is None:
            raise HTTPException(404, f"no saved run for {gold_id}")
        return found

    @app.get("/api/replays/{gold_id}/pages")
    def replay_pages(gold_id: str) -> dict[str, Any]:
        pdf = runner.gold_pdf(gold_id)
        pages = runner.page_texts(pdf) if pdf else None
        if pages is None:
            raise HTTPException(404, f"no gold PDF for {gold_id}")
        return {"pages": pages}

    @app.get("/api/replays/{gold_id}/file")
    def replay_file(gold_id: str) -> FileResponse:
        pdf = runner.gold_pdf(gold_id)
        if pdf is None:
            raise HTTPException(404, f"no gold PDF for {gold_id}")
        return FileResponse(pdf, media_type="application/pdf")

    # ---- live runs ------------------------------------------------------------------------

    @app.get("/api/samples")
    def sample_index() -> list[dict[str, Any]]:
        return sample_list()

    @app.post("/api/runs")
    async def start_run(
        file: Annotated[UploadFile | None, File()] = None,
        sample: Annotated[str | None, Form()] = None,
        rerun: Annotated[str | None, Form()] = None,
        domain: Annotated[str | None, Form()] = None,
        classification: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        """Start a run on an upload, a guardrail sample, or the document of an earlier run
        (``rerun``, used to answer the classification question)."""
        run_id, folder = runs.new_folder()
        if file is not None and file.filename:
            document = folder / runner.safe_name(file.filename)
            await save_upload(file, document)
        elif sample:
            if sample not in sample_names:
                raise HTTPException(400, f"unknown sample {sample}")
            document = folder / sample
            document.write_bytes((samples / sample).read_bytes())
        elif rerun:
            earlier = find_run(rerun)
            document = folder / earlier.document.name
            document.write_bytes(earlier.document.read_bytes())
        else:
            raise HTTPException(400, "give a file, a sample or a run to repeat")
        run = runs.start(run_id, folder, document, domain, classification, background)
        return run.summary()

    @app.get("/api/runs")
    def run_list() -> list[dict[str, Any]]:
        return [r.summary() for r in reversed(runs.all())]

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        run = find_run(run_id)
        return {**run.summary(), "events": run.events, "result": run.result()}

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str) -> StreamingResponse:
        """Server-sent events: each trace event as it is written, then ``done``."""
        run = find_run(run_id)

        async def stream():
            sent = 0
            while True:
                finished = run.done
                while sent < len(run.events):
                    yield f"data: {json.dumps(run.events[sent], ensure_ascii=False)}\n\n"
                    sent += 1
                if finished:
                    yield f"event: done\ndata: {json.dumps(run.summary())}\n\n"
                    return
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/runs/{run_id}/pages")
    def run_pages(run_id: str) -> dict[str, Any]:
        pages = runner.page_texts(find_run(run_id).document)
        if pages is None:
            raise HTTPException(404, "the document cannot be read")
        return {"pages": pages}

    @app.get("/api/runs/{run_id}/file")
    def run_file(run_id: str) -> FileResponse:
        run = find_run(run_id)
        media = "application/pdf" if run.document.suffix.lower() == ".pdf" else "text/plain"
        return FileResponse(run.document, media_type=media)

    @app.get("/api/runs/{run_id}/trace")
    def run_trace(run_id: str) -> FileResponse:
        run = find_run(run_id)
        return FileResponse(run.trace_path, filename=f"{run_id}.trace.jsonl")

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


async def save_upload(file: UploadFile, target: Path) -> None:
    """Write an upload to disk in chunks, refusing it once it passes the size limit, with
    1 MB to spare so the document gate can still report ``file_too_large`` itself."""
    limit = DocumentLimits.from_env().max_bytes + CHUNK
    size = 0
    with target.open("wb") as out:
        while chunk := await file.read(CHUNK):
            size += len(chunk)
            if size > limit:
                out.close()
                target.unlink(missing_ok=True)
                raise HTTPException(413, "the file is larger than the document limit")
            out.write(chunk)


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port)
