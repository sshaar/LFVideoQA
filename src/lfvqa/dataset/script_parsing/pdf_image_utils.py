"""Render PDF pages to PNG images for vision-input parsing.

We use `pypdfium2` (pure-python, no system dependency) so the pipeline runs the
same on every machine. Pages are rendered at a configurable scale; 2.0 yields
roughly 144 DPI on a US-letter PDF, which is the OpenAI vision sweet spot —
text stays crisp without ballooning the base64 payload.

Encoding a rendered page to a data URL is a backend concern, not a PDF one, so
it lives in `lfvqa.common.images.png_to_data_url`.
"""

import io
from pathlib import Path
from typing import Iterator

import pypdfium2 as pdfium


# Default render scale (1.0 = 72 DPI). 2.0 ≈ 144 DPI — text is sharp,
# PNG sizes are typically 200–500 KB per letter-size page.
DEFAULT_RENDER_SCALE = 2.0

# First line of a Git LFS pointer file (see git-lfs.github.com/spec/v1).
_LFS_POINTER_MARKER = b"version https://git-lfs.github.com/spec/v1"


def _open_document(pdf_path: Path) -> pdfium.PdfDocument:
    """Open a PDF, turning the two common "not a real PDF" cases into a clear error.

    The data repo tracks scripts via Git LFS, so a checkout without `git lfs pull`
    leaves ~130-byte pointer stubs in place of the binaries. pypdfium2 would report
    only an opaque "Data format error"; detect the stub and say what to do instead.
    """
    with open(pdf_path, "rb") as f:
        head = f.read(len(_LFS_POINTER_MARKER))
    if head == _LFS_POINTER_MARKER:
        raise ValueError(
            f"{pdf_path} is an unfetched Git LFS pointer, not a PDF. "
            f"Run `git lfs pull` in the data repo to download the real file."
        )
    return pdfium.PdfDocument(str(pdf_path))


def render_page_png(pdf_path: Path, page_index_zero: int,
                    scale: float = DEFAULT_RENDER_SCALE) -> bytes:
    """Render one page (0-indexed) of `pdf_path` to PNG bytes."""
    pdf = _open_document(pdf_path)
    try:
        page = pdf[page_index_zero]
        img = page.render(scale=scale).to_pil()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        pdf.close()


def iter_page_images(pdf_path: Path, scale: float = DEFAULT_RENDER_SCALE
                     ) -> Iterator[tuple[int, bytes]]:
    """Yield (page_number, png_bytes) for every page. Page numbers 1-indexed.

    Opens the PDF once and walks pages; cheaper than calling
    `render_page_png` per page.
    """
    pdf = _open_document(pdf_path)
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            img = page.render(scale=scale).to_pil()
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            yield i + 1, buf.getvalue()
    finally:
        pdf.close()


def page_count(pdf_path: Path) -> int:
    pdf = _open_document(pdf_path)
    try:
        return len(pdf)
    finally:
        pdf.close()
