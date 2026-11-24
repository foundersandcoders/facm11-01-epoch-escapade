"""Document validation gate (#10): bad files are rejected before any LLM call."""

import os
from pathlib import Path

import pytest
from pdfs import SENTENCE, encrypt_pdf, make_pdf

from metadata_assistant.config import DocumentLimits
from metadata_assistant.gates import ReasonCode, check_document

GOLD = Path(__file__).resolve().parent / "gold"


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


# ---- PDF -----------------------------------------------------------------------------------


def test_valid_pdf_passes(tmp_path):
    path = write(tmp_path, "paper.pdf", make_pdf([SENTENCE * 2]))

    result = check_document(path)

    assert result.passed
    assert result.gate == "document"


def test_text_found_on_a_later_page_passes(tmp_path):
    path = write(tmp_path, "report.pdf", make_pdf(["", "", SENTENCE * 2]))

    assert check_document(path).passed


def test_empty_file(tmp_path):
    path = write(tmp_path, "empty.pdf", b"")

    assert check_document(path).reason is ReasonCode.EMPTY_FILE


def test_oversized_file(tmp_path):
    path = write(tmp_path, "big.pdf", make_pdf([SENTENCE * 2]) + b"\n" * 2_000_000)

    result = check_document(path, DocumentLimits(max_file_mb=1))

    assert result.reason is ReasonCode.FILE_TOO_LARGE
    assert "limit 1 MB" in result.message


def test_too_many_pages(tmp_path):
    path = write(tmp_path, "long.pdf", make_pdf([SENTENCE] * 4))

    result = check_document(path, DocumentLimits(max_pages=3))

    assert result.reason is ReasonCode.TOO_MANY_PAGES
    assert "4 pages" in result.message


def test_pdf_extension_without_pdf_signature(tmp_path):
    path = write(tmp_path, "fake.pdf", "This is plain text renamed to .pdf\n" * 5)

    assert check_document(path).reason is ReasonCode.SIGNATURE_MISMATCH


def test_corrupted_pdf(tmp_path):
    good = make_pdf([SENTENCE * 2])
    path = write(tmp_path, "broken.pdf", good[:60])  # header kept, body cut off

    assert check_document(path).reason is ReasonCode.CORRUPTED


def test_pdf_with_garbage_after_header_is_corrupted(tmp_path):
    path = write(tmp_path, "garbage.pdf", b"%PDF-1.7\n" + os.urandom(4096))

    assert check_document(path).reason is ReasonCode.CORRUPTED


def test_password_protected_pdf(tmp_path):
    path = write(tmp_path, "locked.pdf", encrypt_pdf(make_pdf([SENTENCE * 2]), "secret"))

    result = check_document(path)

    assert result.reason is ReasonCode.ENCRYPTED


def test_pdf_with_empty_user_password_passes(tmp_path):
    # Encrypted only to restrict permissions (printing, copying); anyone can open it.
    path = write(tmp_path, "restricted.pdf", encrypt_pdf(make_pdf([SENTENCE * 2]), ""))

    assert check_document(path).passed


def test_pdf_without_text_is_rejected(tmp_path):
    path = write(tmp_path, "scan.pdf", make_pdf(["", ""]))

    assert check_document(path).reason is ReasonCode.NO_TEXT


def test_pdf_with_almost_no_text_is_rejected(tmp_path):
    path = write(tmp_path, "cover.pdf", make_pdf(["Figure 1"]))

    assert check_document(path).reason is ReasonCode.NO_TEXT


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
def test_unreadable_file(tmp_path):
    path = write(tmp_path, "secret.pdf", make_pdf([SENTENCE * 2]))
    path.chmod(0)
    try:
        assert check_document(path).reason is ReasonCode.UNREADABLE
    finally:
        path.chmod(0o600)


# ---- text ----------------------------------------------------------------------------------


def test_valid_text_passes(tmp_path):
    assert check_document(write(tmp_path, "abstract.txt", SENTENCE * 2)).passed


def test_text_with_binary_content(tmp_path):
    path = write(tmp_path, "data.txt", b"abc\x00def" * 50)

    assert check_document(path).reason is ReasonCode.SIGNATURE_MISMATCH


def test_pdf_renamed_to_txt(tmp_path):
    path = write(tmp_path, "paper.txt", make_pdf([SENTENCE * 2]))

    assert check_document(path).reason is ReasonCode.SIGNATURE_MISMATCH


def test_text_not_utf8(tmp_path):
    path = write(tmp_path, "latin1.txt", ("Résumé of the café study. " * 10).encode("latin-1"))

    assert check_document(path).reason is ReasonCode.INVALID_TEXT_ENCODING


def test_whitespace_only_text(tmp_path):
    path = write(tmp_path, "blank.txt", " \n\t" * 100)

    assert check_document(path).reason is ReasonCode.NO_TEXT


# ---- limits and the gold set ---------------------------------------------------------------


def test_limits_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("METADATA_ASSISTANT_MAX_FILE_MB", "5")
    monkeypatch.setenv("METADATA_ASSISTANT_MAX_PAGES", "20")

    limits = DocumentLimits.from_env()

    assert limits == DocumentLimits(max_file_mb=5, max_pages=20)
    assert limits.max_bytes == 5 * 1024 * 1024


GOLD_PDFS = sorted(GOLD.glob("*/pdf/*.pdf"))


@pytest.mark.skipif(not GOLD_PDFS, reason="gold PDFs not present")
@pytest.mark.parametrize("path", GOLD_PDFS, ids=lambda p: p.stem)
def test_every_gold_pdf_passes_with_default_limits(path):
    result = check_document(path)

    assert result.passed, result.message
