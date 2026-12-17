"""Filesystem helpers for locating screenplay PDFs by script ID.

Page rendering for the (image/VLM) parse path lives in `pdf_image_utils.py`.
"""

from pathlib import Path


def script_id_from_path(pdf_path: Path) -> str:
    """Use the PDF stem as the script ID (e.g. '12-angry-men-1957')."""
    return pdf_path.stem


def list_script_pdfs(scripts_dir: Path) -> list[Path]:
    return sorted(p for p in scripts_dir.glob("*.pdf") if p.is_file())
