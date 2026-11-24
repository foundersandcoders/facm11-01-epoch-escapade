"""Document loader (#11): the text of one document, page by page.

The agent never opens files. The CLI loads the validated document once, here, and the
agent reads it only through the ``read_pages`` and ``search_document`` tools (``tools.py``),
which are bound to this one ``Document``. Page numbers start at 1, as printed in a PDF
viewer, so evidence can cite them (#16).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pypdf

# Plain-text files have no pages. A form feed is the conventional page break; without one,
# the whole file is page 1.
FORM_FEED = "\f"


@dataclass(frozen=True)
class Document:
    path: Path
    pages: tuple[str, ...]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def page(self, number: int) -> str:
        """The text of page ``number`` (1-based)."""
        if not 1 <= number <= self.page_count:
            raise ValueError(
                f"page {number} does not exist (the document has pages 1-{self.page_count})"
            )
        return self.pages[number - 1]


def load_document(path: Path) -> Document:
    """Extract the text of every page. Run only on a file that passed the gates."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with quiet_pypdf():
            reader = pypdf.PdfReader(path)
            if reader.is_encrypted:
                reader.decrypt("")
            pages = tuple((page.extract_text() or "") for page in reader.pages)
    elif suffix == ".txt":
        pages = tuple(path.read_text(encoding="utf-8").split(FORM_FEED))
    else:
        raise ValueError(f"cannot load {path.name}: unsupported file type {suffix}")
    return Document(path=path.resolve(), pages=pages)


@contextmanager
def quiet_pypdf() -> Iterator[None]:
    """pypdf logs font warnings while extracting text; they are noise in CLI output."""
    logger = logging.getLogger("pypdf")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(level)
