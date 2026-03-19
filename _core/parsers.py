from __future__ import annotations

from pathlib import Path


def parse_txt_or_md(path: str) -> str:
    p = Path(path)
    return p.read_text(encoding="utf-8", errors="ignore")


def parse_pdf(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def parse_file(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in {".txt", ".md", ".markdown"}:
        return parse_txt_or_md(path)
    if ext == ".pdf":
        return parse_pdf(path)
    raise ValueError(f"暂不支持该文件类型: {ext}")
