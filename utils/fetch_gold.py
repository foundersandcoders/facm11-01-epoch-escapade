"""Download the gold set PDFs listed in tests/gold/<domain>/documents.yaml.

Each document entry has a direct ``pdf`` link and the ``sha256`` of the copy the labels were
made from. Files are saved as tests/gold/<domain>/pdf/<id>.pdf. A file that is already
present with the right checksum is skipped, so the script is safe to re-run.

    python utils/fetch_gold.py                  # fetch anything missing, verify everything
    python utils/fetch_gold.py --domain railway
    python utils/fetch_gold.py --verify-only    # check the files in the repo, no network
    python utils/fetch_gold.py --force          # download again even if present

Exit status is 1 if any document is missing, is not a PDF, or has a different checksum.
A changed checksum means the source now serves a different file: check that the labels
still hold before updating the hash.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path

import yaml

GOLD = Path(__file__).resolve().parents[1] / "tests" / "gold"
DOMAINS = ("cancer", "railway")
# A generic client name: several sources reject requests without a User-Agent.
USER_AGENT = "metadata-assistant-gold-fetch/0.1"
TIMEOUT_S = 120


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310
        return response.read()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(data: bytes, expected_sha256: str | None) -> str | None:
    """Return a problem description, or None if the file is acceptable."""
    if not data.startswith(b"%PDF"):
        return "not a PDF (the source may have returned an error or login page)"
    if expected_sha256 and sha256(data) != expected_sha256:
        return f"checksum {sha256(data)[:12]}… does not match the recorded {expected_sha256[:12]}…"
    return None


def fetch_domain(
    domain: str,
    *,
    gold: Path = GOLD,
    fetch: Callable[[str], bytes] = download,
    force: bool = False,
    verify_only: bool = False,
) -> list[str]:
    """Fetch or verify one domain's PDFs. Returns a list of problems (empty if all good)."""
    documents = yaml.safe_load((gold / domain / "documents.yaml").read_text())
    out_dir = gold / domain / "pdf"
    out_dir.mkdir(exist_ok=True)
    problems = []
    for doc in documents:
        doc_id, url, expected = doc["id"], doc.get("pdf"), doc.get("sha256")
        path = out_dir / f"{doc_id}.pdf"

        if path.exists() and not force:
            problem = check(path.read_bytes(), expected)
            if problem is None:
                print(f"  ok       {doc_id}")
                continue
            if verify_only:
                problems.append(f"{doc_id}: {problem}")
                print(f"  BAD      {doc_id}: {problem}")
                continue
        elif verify_only:
            problems.append(f"{doc_id}: missing")
            print(f"  MISSING  {doc_id}")
            continue

        if not url:
            problems.append(f"{doc_id}: no 'pdf' link in documents.yaml")
            print(f"  NO LINK  {doc_id}")
            continue
        try:
            data = fetch(url)
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            problems.append(f"{doc_id}: download failed: {e}")
            print(f"  FAILED   {doc_id}: {e}")
            continue
        problem = check(data, expected)
        if problem:
            problems.append(f"{doc_id}: {problem}")
            print(f"  BAD      {doc_id}: {problem}")
            continue
        path.write_bytes(data)
        print(
            f"  saved    {doc_id} ({len(data) / 1e6:.1f} MB)"
            + ("" if expected else f" sha256={sha256(data)}")
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--domain", choices=DOMAINS, help="only this domain (default: all)")
    parser.add_argument("--force", action="store_true", help="download even if the file is present")
    parser.add_argument("--verify-only", action="store_true", help="check local files; no network")
    args = parser.parse_args(argv)

    problems = []
    for domain in [args.domain] if args.domain else DOMAINS:
        print(domain)
        problems += fetch_domain(domain, force=args.force, verify_only=args.verify_only)
    if problems:
        print(f"\n{len(problems)} problem(s):", *problems, sep="\n  ")
        return 1
    print("\nAll gold PDFs present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
