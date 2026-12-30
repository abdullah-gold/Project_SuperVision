"""OCR, ASR and TTS job-submission routes (Phase 9)."""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from backend.schemas import (
    OCR_LANGUAGE_PATTERN,
    JobSubmitResponse,
    TTSRequest,
)
from backend.services.tasks import asr_task, ocr_task, tts_task

from .deps import (
    bad_request,
    get_queue,
    get_services,
    get_settings,
    job_submit_payload,
    read_upload_limited,
    require_auth,
    submit_job_or_http,
)

router = APIRouter(prefix="/api/v1", tags=["media"], dependencies=[Depends(require_auth)])

_OCR_LANG_RE = re.compile(OCR_LANGUAGE_PATTERN)


@router.post("/ocr", status_code=202, response_model=JobSubmitResponse)
async def submit_ocr(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
) -> dict[str, object]:
    """Queue an OCR job for an uploaded image and return 202 + job id."""
    if language is not None and not _OCR_LANG_RE.fullmatch(language):
        raise bad_request("invalid_language", "language must look like 'bn+en' or 'en'.")
    settings = get_settings(request)
    raw = await read_upload_limited(file, int(settings.max_upload_mb) * 1024 * 1024)
    services = get_services(request)
    queue = get_queue(request)
    job = submit_job_or_http(
        queue,
        "ocr",
        ocr_task(services, raw, language=language),
        meta={"size_bytes": len(raw), "language": language},
    )
    return job_submit_payload(job)


@router.post("/asr", status_code=202, response_model=JobSubmitResponse)
async def submit_asr(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
) -> dict[str, object]:
    """Queue an ASR job for an uploaded audio file and return 202 + job id."""
    if language is not None and not _OCR_LANG_RE.fullmatch(language):
        raise bad_request("invalid_language", "language must be a 2-5 letter code such as 'bn'.")
    settings = get_settings(request)
    raw = await read_upload_limited(file, int(settings.max_upload_mb) * 1024 * 1024)
    services = get_services(request)
    queue = get_queue(request)
    job = submit_job_or_http(
        queue,
        "asr",
        asr_task(
            services,
            raw,
            language=language,
            max_audio_s=float(settings.asr_max_audio_s),
        ),
        meta={"size_bytes": len(raw), "language": language},
    )
    return job_submit_payload(job)


@router.post("/tts", status_code=202, response_model=JobSubmitResponse)
async def submit_tts(request: Request, body: TTSRequest) -> dict[str, object]:
    """Queue a TTS job; poll the job until it succeeds to fetch base64 WAV audio."""
    services = get_services(request)
    queue = get_queue(request)
    job = submit_job_or_http(
        queue,
        "tts",
        tts_task(services, body),
        meta={"chars": len(body.text), "language": body.language},
    )
    return job_submit_payload(job)


__all__ = ["router"]
