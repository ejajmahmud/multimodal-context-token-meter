"""CLI entrypoint for multimodal-context-token-meter."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import ContextMeterError, measure_multimodal_context


def _demo_parts() -> List[dict]:
    return [
        {"modality": "text", "label": "system_prompt", "text": "Inspect the UI mockup, audio standup, and spec PDF."},
        {"modality": "image", "label": "dashboard_4k.png", "width": 3840, "height": 2160, "detail": "high"},
        {"modality": "audio", "label": "standup_clip.mp3", "duration_ms": 120000},
        {"modality": "pdf", "label": "design_spec.pdf", "pages": 10, "include_text": True, "include_images": True, "media_resolution": "high"},
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="multimodal-context-token-meter",
        description="Meter unified context budgets across UTF-8 text, images, audio, and PDFs.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in multimodal metering demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with 'parts' and optional 'context_limit'")
    parser.add_argument("--limit", type=int, default=16384, help="Context window limit in tokens")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            report = measure_multimodal_context(_demo_parts(), context_limit=args.limit)
            print(json.dumps({"demo": True, "report": report.to_dict()}, indent=2))
            return 0

        if not args.input:
            parser.error("Provide --input <file.json> or --demo")

        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        parts = raw["parts"] if isinstance(raw, dict) else raw
        limit = int(raw.get("context_limit", args.limit)) if isinstance(raw, dict) else args.limit
        report = measure_multimodal_context(parts, context_limit=limit)
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, ContextMeterError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
