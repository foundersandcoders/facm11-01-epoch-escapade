"""Request validation gate (#9): every failure has a named reason code."""

import os

import pytest

from metadata_assistant.gates import (
    ALLOWED_SUFFIXES,
    GateResult,
    ReasonCode,
    check_request,
    supported_domains,
)


@pytest.fixture
def domains_dir(tmp_path):
    root = tmp_path / "domains"
    for name in ("cancer", "railway", "_example"):
        (root / name).mkdir(parents=True)
        (root / name / "fields.yaml").write_text("{}")
        (root / name / "domain.yaml").write_text("{}")
        (root / name / "prompt.md").write_text("Guidance.")
    (root / "no_pack").mkdir()  # a folder without the pack files is not a domain
    (root / "half_pack").mkdir()
    (root / "half_pack" / "fields.yaml").write_text("{}")  # domain.yaml missing
    return root


@pytest.fixture
def document(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.7")
    return path


def test_valid_request_passes(document, domains_dir):
    result = check_request(document, "cancer", domains_dir=domains_dir)

    assert result == GateResult(gate="request", passed=True)


def test_domain_is_optional(document, domains_dir):
    assert check_request(document, None, domains_dir=domains_dir).passed


def test_missing_file(tmp_path, domains_dir):
    result = check_request(tmp_path / "nope.pdf", domains_dir=domains_dir)

    assert not result.passed
    assert result.reason is ReasonCode.FILE_NOT_FOUND
    assert "does not exist" in result.message


def test_directory_is_not_a_file(tmp_path, domains_dir):
    folder = tmp_path / "folder.pdf"
    folder.mkdir()

    result = check_request(folder, domains_dir=domains_dir)

    assert result.reason is ReasonCode.NOT_A_FILE


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need a POSIX system")
def test_named_pipe_is_not_a_regular_file(tmp_path, domains_dir):
    pipe = tmp_path / "pipe.pdf"
    os.mkfifo(pipe)

    assert check_request(pipe, domains_dir=domains_dir).reason is ReasonCode.NOT_A_FILE


@pytest.mark.parametrize("name", ["reads.bam", "slides.pptx", "archive.zip", "README"])
def test_unsupported_file_type(tmp_path, domains_dir, name):
    path = tmp_path / name
    path.write_bytes(b"data")

    result = check_request(path, domains_dir=domains_dir)

    assert result.reason is ReasonCode.UNSUPPORTED_FILE_TYPE
    assert ".pdf" in result.message


def test_file_type_check_ignores_case(tmp_path, domains_dir):
    path = tmp_path / "PAPER.PDF"
    path.write_bytes(b"%PDF-1.7")

    assert check_request(path, domains_dir=domains_dir).passed


def test_allow_list_is_pdf_and_text():
    assert ALLOWED_SUFFIXES == {".pdf", ".txt"}


@pytest.mark.parametrize("domain", ["genomics", "_example", "no_pack", "Cancer", ""])
def test_unsupported_domain(document, domains_dir, domain):
    result = check_request(document, domain, domains_dir=domains_dir)

    assert result.reason is ReasonCode.UNSUPPORTED_DOMAIN
    assert "cancer, railway" in result.message


def test_file_is_checked_before_domain(tmp_path, domains_dir):
    result = check_request(tmp_path / "nope.pdf", "genomics", domains_dir=domains_dir)

    assert result.reason is ReasonCode.FILE_NOT_FOUND


def test_supported_domains_skips_reference_and_incomplete_packs(domains_dir):
    assert supported_domains(domains_dir) == {"cancer", "railway"}


def test_supported_domains_of_missing_folder_is_empty(tmp_path):
    assert supported_domains(tmp_path / "missing") == frozenset()


def test_real_repository_domains_are_supported():
    assert supported_domains() == {"cancer", "railway"}
