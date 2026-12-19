"""Tests for the ClipClair backend API.

These tests only exercise input-validation logic: the health endpoint,
rejection of unsupported target languages, and forbidden file extensions.
No real video file, ffmpeg, Whisper model, or paid service is required.
"""

import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

# Allow importing the backend application when pytest runs from the repo root.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app, validate_video_file  # noqa: E402

client = TestClient(app)


def test_health_returns_200_with_expected_json():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "clipclair-backend"


def test_analyze_rejects_invalid_target_language():
    # A fake but structurally valid upload is enough: the language check
    # happens before any video processing, so no real video file is needed.
    files = {"file": ("sample.mp4", b"not-a-real-video", "video/mp4")}
    response = client.post(
        "/api/analyze",
        files=files,
        data={"target_language": "de"},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Unsupported language" in detail


def test_validate_video_file_rejects_forbidden_extension():
    with pytest.raises(HTTPException) as exc_info:
        validate_video_file("payload.exe", "video/mp4")
    assert exc_info.value.status_code == 400
    assert "Invalid file extension" in exc_info.value.detail
