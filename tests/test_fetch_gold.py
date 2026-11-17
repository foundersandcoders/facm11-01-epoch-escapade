"""utils/fetch_gold.py, tested offline with a fake downloader."""

import hashlib

import pytest
from fetch_gold import fetch_domain

PDF = b"%PDF-1.7 fake document"
SHA = hashlib.sha256(PDF).hexdigest()


@pytest.fixture
def gold(tmp_path):
    (tmp_path / "cancer").mkdir()
    (tmp_path / "cancer" / "documents.yaml").write_text(
        f"- id: cancer-01\n  pdf: https://example.org/a.pdf\n  sha256: {SHA}\n"
    )
    return tmp_path


def test_downloads_missing_pdf_and_skips_it_next_time(gold):
    calls = []

    def fetch(url):
        calls.append(url)
        return PDF

    assert fetch_domain("cancer", gold=gold, fetch=fetch) == []
    assert (gold / "cancer" / "pdf" / "cancer-01.pdf").read_bytes() == PDF
    assert fetch_domain("cancer", gold=gold, fetch=fetch) == []
    assert calls == ["https://example.org/a.pdf"]


def test_rejects_a_non_pdf_response(gold):
    problems = fetch_domain("cancer", gold=gold, fetch=lambda url: b"<html>Access Denied</html>")

    assert problems == [
        "cancer-01: not a PDF (the source may have returned an error or login page)"
    ]
    assert not (gold / "cancer" / "pdf" / "cancer-01.pdf").exists()


def test_rejects_a_changed_file(gold):
    problems = fetch_domain("cancer", gold=gold, fetch=lambda url: b"%PDF-1.7 a newer version")

    assert len(problems) == 1 and "does not match the recorded" in problems[0]


def test_verify_only_reports_missing_files_without_downloading(gold):
    def fetch(url):
        raise AssertionError("verify-only must not download")

    assert fetch_domain("cancer", gold=gold, fetch=fetch, verify_only=True) == [
        "cancer-01: missing"
    ]


def test_download_errors_are_reported_not_raised(gold):
    def fetch(url):
        raise OSError("timed out")

    assert fetch_domain("cancer", gold=gold, fetch=fetch) == [
        "cancer-01: download failed: timed out"
    ]
