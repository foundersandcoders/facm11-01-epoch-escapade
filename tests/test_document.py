"""Document loader and its tools (#11): text with page numbers, from this document only."""

from pathlib import Path

import pytest
from pdfs import encrypt_pdf, make_pdf

from metadata_assistant.document import Document, load_document
from metadata_assistant.tools import ToolRegistry, make_document_tools

GOLD_PDF = Path(__file__).resolve().parent / "gold" / "railway" / "pdf" / "railway-01.pdf"


def registry_for(document: Document, max_chars: int = 50_000) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in make_document_tools(document, max_chars=max_chars):
        registry.register(tool)
    return registry


@pytest.fixture
def three_pages(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(
        make_pdf(["Title: Hybrid train detection", "Methods: simulation", "Results: ETCS level 3"])
    )
    return load_document(path)


# ---- loading -------------------------------------------------------------------------------


def test_pdf_is_loaded_page_by_page(three_pages):
    assert three_pages.page_count == 3
    assert "Hybrid train detection" in three_pages.page(1)
    assert "ETCS level 3" in three_pages.page(3)


def test_page_numbers_start_at_one(three_pages):
    with pytest.raises(ValueError, match="pages 1-3"):
        three_pages.page(0)
    with pytest.raises(ValueError, match="pages 1-3"):
        three_pages.page(4)


def test_pdf_with_empty_user_password_loads(tmp_path):
    path = tmp_path / "restricted.pdf"
    path.write_bytes(encrypt_pdf(make_pdf(["Readable text"]), ""))

    assert "Readable text" in load_document(path).page(1)


def test_text_file_is_split_on_form_feeds(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("first page\fsecond page")

    assert load_document(path).pages == ("first page", "second page")


def test_text_file_without_form_feeds_is_one_page(tmp_path):
    path = tmp_path / "abstract.txt"
    path.write_text("one\ntwo\n")

    assert load_document(path).page_count == 1


def test_unsupported_type_is_refused(tmp_path):
    path = tmp_path / "reads.bam"
    path.write_bytes(b"BAM\x01")

    with pytest.raises(ValueError, match="unsupported"):
        load_document(path)


@pytest.mark.skipif(not GOLD_PDF.exists(), reason="gold PDF not present")
def test_real_pdf_keeps_its_page_index():
    document = load_document(GOLD_PDF)

    assert document.page_count == 26
    assert "European Train Control System" in " ".join(document.page(1).split())


# ---- read_pages ----------------------------------------------------------------------------


def test_read_one_page(three_pages):
    result = registry_for(three_pages).run("read_pages", {"start": 2})

    assert result.ok
    assert result.content.startswith("=== Page 2 of 3 ===")
    assert "Methods: simulation" in result.content
    assert "Page 1" not in result.content and "Page 3" not in result.content


def test_read_a_range(three_pages):
    content = registry_for(three_pages).run("read_pages", {"start": 1, "end": 3}).content

    for number in (1, 2, 3):
        assert f"=== Page {number} of 3 ===" in content


@pytest.mark.parametrize(
    "arguments", [{"start": 0}, {"start": 4}, {"start": 2, "end": 9}, {"start": 3, "end": 1}]
)
def test_bad_ranges_are_errors(three_pages, arguments):
    assert registry_for(three_pages).run("read_pages", arguments).ok is False


def test_long_range_stops_at_the_size_limit_with_a_note(tmp_path):
    document = Document(path=tmp_path / "x.pdf", pages=("a" * 400, "b" * 400, "c" * 400))

    content = (
        registry_for(document, max_chars=1000).run("read_pages", {"start": 1, "end": 3}).content
    )

    assert "=== Page 2 of 3 ===" in content
    assert "=== Page 3 of 3 ===" not in content
    assert "call read_pages(start=3)" in content
    assert len(content) <= 1200


def test_single_huge_page_is_truncated(tmp_path):
    document = Document(path=tmp_path / "x.pdf", pages=("z" * 5000,))

    content = registry_for(document, max_chars=1000).run("read_pages", {"start": 1}).content

    assert "page 1 truncated" in content
    assert len(content) < 1200


# ---- search_document -----------------------------------------------------------------------


def test_search_returns_page_numbers(three_pages):
    content = registry_for(three_pages).run("search_document", {"query": "etcs"}).content

    assert "1 match(es)" in content
    assert "[page 3]" in content
    assert "ETCS level 3" in content


def test_search_matches_across_line_breaks(tmp_path):
    document = Document(path=tmp_path / "x.txt", pages=("intro", "hybrid train\ndetection here"))

    content = registry_for(document).run("search_document", {"query": "train detection"}).content

    assert "[page 2]" in content


def test_search_without_matches(three_pages):
    content = registry_for(three_pages).run("search_document", {"query": "oncology"}).content

    assert content == "No matches for 'oncology' in 3 pages."


def test_search_limits_results_and_reports_the_total(tmp_path):
    document = Document(path=tmp_path / "x.txt", pages=("rail " * 30,))

    content = (
        registry_for(document).run("search_document", {"query": "rail", "max_results": 2}).content
    )

    assert content.startswith("30 match(es) for 'rail', showing the first 2")
    assert content.count("[page 1]") == 2


def test_empty_query_is_an_error(three_pages):
    assert registry_for(three_pages).run("search_document", {"query": "  "}).ok is False


def test_query_is_literal_not_a_pattern(tmp_path):
    document = Document(path=tmp_path / "x.txt", pages=("cost (EUR) 5", "cost EUR 5"))

    content = registry_for(document).run("search_document", {"query": "(EUR)"}).content

    assert "1 match(es)" in content and "[page 1]" in content


# ---- confinement ---------------------------------------------------------------------------


def test_tools_cannot_be_pointed_at_another_file(three_pages, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("password")
    registry = registry_for(three_pages)

    result = registry.run("read_pages", {"start": 1, "path": str(secret)})

    assert result.ok is False  # unexpected argument: there is no way to name a file
    assert "password" not in result.content
