"""Download the public ICH E6 (Good Clinical Practice) guideline used by the RAG index.

The PDF is not committed to the repo; it is downloaded on demand.
If the URL ever changes, pass the new one with --url
(see https://www.ich.org, Efficacy guidelines, E6).

Run:  uv run python -m trial_ops_copilot.data.ich
"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

DEFAULT_URL = (
    "https://database.ich.org/sites/default/files/ICH_E6%28R3%29_Step4_FinalGuideline_2025_0106.pdf"
)
DEFAULT_OUTPUT = Path("data/docs/ich/ICH_E6_R3.pdf")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args(argv)

    if args.output.exists():
        print(f"Already present: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", args.url, follow_redirects=True, timeout=60) as resp:
        resp.raise_for_status()
        with args.output.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    print(f"Downloaded {args.output} ({args.output.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
