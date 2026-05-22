from __future__ import annotations

import json
import sys


def main() -> None:
    try:
        import fitz
    except ImportError:
        print(json.dumps({"ok": False, "reason": "missing_pdf_dependency", "text": ""}))
        return

    try:
        raw = sys.stdin.buffer.read()
        with fitz.open(stream=raw, filetype="pdf") as pdf:
            pages = [page.get_text("text").strip() for page in pdf]
        text = "\n\n".join(page for page in pages if page)
        reason = None if text.strip() else "scanned_pdf_no_text"
        print(json.dumps({"ok": True, "reason": reason, "text": text}))
    except Exception as exc:
        print(json.dumps({"ok": False, "reason": "pdf_parse_error", "text": str(exc)}))


if __name__ == "__main__":
    main()
