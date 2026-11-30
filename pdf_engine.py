"""
pdf_engine.py
=============

Lossless PDF utilities with no external API dependencies. Runs the same way in
Google Colab and on production servers (e.g. Hugging Face Spaces).

Install:
    pip install -q "pypdf>=4.0" img2pdf
    (Pillow is installed automatically as a dependency of img2pdf.)

Public API:
    merge_pdfs_lossless(pdf_paths, output_path, custom_bookmarks=None) -> dict
    images_to_pdf_lossless(image_paths, output_path) -> dict
    extract_preview_text(pdf_path, max_pages=2) -> str

How quality is preserved:
    * Merging uses ``PdfWriter.append()``, which copies each page and the
      objects it references (image streams, embedded fonts, vector content
      streams) as-is. Nothing is rendered, rasterized, downsampled or
      re-encoded, and no compression is applied, so stream data stays
      byte-identical to the source. Only the file container changes (object
      numbers, cross-reference table), which is unavoidable in any merge.
    * Image conversion uses ``img2pdf``, which embeds JPEG data directly
      (DCTDecode) and PNG data without lossy re-encoding, at the image's
      native pixel resolution.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import img2pdf
from pypdf import PdfReader, PdfWriter

__all__ = [
    "PdfEngineError",
    "merge_pdfs_lossless",
    "images_to_pdf_lossless",
    "extract_preview_text",
]

logger = logging.getLogger(__name__)


class PdfEngineError(Exception):
    """Raised for any user-facing failure in this module (bad input, I/O, etc.)."""


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _natural_key(path: str) -> list:
    """Sort key giving natural order by filename: 'file2.pdf' < 'file10.pdf'."""
    name = os.path.basename(path)
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _ensure_parent_dir(output_path: str) -> None:
    """Create the output file's parent directory if it doesn't exist."""
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)


def _size_kb(path: str) -> float:
    """File size in kilobytes, rounded to 2 decimals."""
    return round(os.path.getsize(path) / 1024, 2)


def _open_reader(path: str) -> PdfReader:
    """
    Open a PDF for reading, with clear errors.

    Encrypted PDFs that open with an empty password are decrypted transparently;
    anything needing a real password raises PdfEngineError.
    """
    if not os.path.isfile(path):
        raise PdfEngineError(f"File not found: {path}")
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise PdfEngineError(
                f"'{os.path.basename(path)}' is password-protected. "
                "Remove the password first."
            )
        return reader
    except PdfEngineError:
        raise
    except Exception as exc:  # corrupt file, missing crypto backend, etc.
        raise PdfEngineError(f"Could not read PDF '{path}': {exc}") from exc


# --------------------------------------------------------------------------- #
# Function 1: lossless merge
# --------------------------------------------------------------------------- #
def merge_pdfs_lossless(
    pdf_paths: list[str],
    output_path: str,
    custom_bookmarks: list[str] | None = None,
) -> dict:
    """
    Merge PDFs into one file without re-encoding, compressing or downsampling.

    Args:
        pdf_paths: Paths of the PDFs to merge.
        output_path: Where to write the merged PDF.
        custom_bookmarks: Optional bookmark titles, one per entry in ``pdf_paths``.
            When provided, the caller's order is enforced (titles are matched to
            files by position) and no sorting happens. When omitted, files are
            sorted in natural filename order. An empty title falls back to the
            filename without its extension.

    Returns:
        dict with keys: output_path, total_pages, file_count, size_kb.

    Raises:
        PdfEngineError: on empty input, length mismatch, unreadable/encrypted
            files, or write failure.
    """
    if not pdf_paths:
        raise PdfEngineError("No PDF files were provided.")
    if custom_bookmarks is not None and len(custom_bookmarks) != len(pdf_paths):
        raise PdfEngineError(
            f"custom_bookmarks has {len(custom_bookmarks)} titles but "
            f"{len(pdf_paths)} files were given; they must match one-to-one."
        )

    out_abs = os.path.abspath(output_path)
    if any(os.path.abspath(p) == out_abs for p in pdf_paths):
        raise PdfEngineError("output_path must not be one of the input files.")

    # Custom order enforced when bookmarks are given; otherwise natural sort.
    if custom_bookmarks is None:
        entries = [(p, None) for p in sorted(pdf_paths, key=_natural_key)]
    else:
        entries = list(zip(pdf_paths, custom_bookmarks))

    try:
        _ensure_parent_dir(output_path)
        with PdfWriter() as writer:
            for path, title in entries:
                reader = _open_reader(path)
                label = (title or "").strip() or Path(path).stem
                # append() copies pages + referenced objects untouched and adds a
                # bookmark pointing at the first page of this document. The
                # source's own outline is nested beneath it.
                writer.append(reader, outline_item=label, import_outline=True)
                logger.info("Appended '%s' (%d pages)", label, len(reader.pages))

            total_pages = len(writer.pages)
            # No compress_* / optimize calls, so streams stay as they were.
            with open(output_path, "wb") as fh:
                writer.write(fh)
    except PdfEngineError:
        raise
    except Exception as exc:
        raise PdfEngineError(f"Merge failed: {exc}") from exc

    return {
        "output_path": output_path,
        "total_pages": total_pages,
        "file_count": len(entries),
        "size_kb": _size_kb(output_path),
    }


# --------------------------------------------------------------------------- #
# Function 2: lossless images -> PDF
# --------------------------------------------------------------------------- #
def images_to_pdf_lossless(image_paths: list[str], output_path: str) -> dict:
    """
    Wrap images in a PDF, one page per image, with no lossy re-encoding.

    JPEG data is embedded verbatim and PNGs are embedded losslessly at their
    native pixel dimensions. PNGs with an alpha channel are stored by img2pdf
    as a color image plus a soft mask (still lossless). If img2pdf cannot
    represent an image (e.g. unsupported alpha/color mode), a clear error is
    raised instead of silently degrading the image.

    Args:
        image_paths: Image files, in the desired page order.
        output_path: Where to write the PDF.

    Returns:
        dict with keys: output_path, total_pages, image_count, size_kb.

    Raises:
        PdfEngineError: on empty input, missing files, unsupported images,
            or write failure.
    """
    if not image_paths:
        raise PdfEngineError("No image files were provided.")
    for p in image_paths:
        if not os.path.isfile(p):
            raise PdfEngineError(f"Image not found: {p}")

    try:
        pdf_bytes = img2pdf.convert(*image_paths)
    except Exception as exc:
        msg = str(exc)
        if "alpha" in msg.lower() or "transparen" in msg.lower():
            raise PdfEngineError(
                "An image has an alpha/transparency channel that cannot be stored "
                "losslessly. Convert it to an opaque RGB image yourself (so you "
                f"control the background color) and retry. Details: {msg}"
            ) from exc
        raise PdfEngineError(f"Image conversion failed: {msg}") from exc

    try:
        _ensure_parent_dir(output_path)
        with open(output_path, "wb") as fh:
            fh.write(pdf_bytes)
        # Count real pages (multi-frame TIFFs yield more pages than files).
        total_pages = len(PdfReader(output_path).pages)
    except Exception as exc:
        raise PdfEngineError(f"Could not write '{output_path}': {exc}") from exc

    return {
        "output_path": output_path,
        "total_pages": total_pages,
        "image_count": len(image_paths),
        "size_kb": _size_kb(output_path),
    }


# --------------------------------------------------------------------------- #
# Function 3: preview text for LLM agents
# --------------------------------------------------------------------------- #
def extract_preview_text(pdf_path: str, max_pages: int = 2) -> str:
    """
    Extract text from the first ``max_pages`` pages of a PDF.

    Useful for letting an LLM agent infer a document's title or topic. Returns
    an empty string for image-only (scanned) PDFs, which contain no text layer.

    Args:
        pdf_path: Path to the PDF.
        max_pages: Number of leading pages to read (must be >= 1).

    Returns:
        Whitespace-normalized text, pages separated by a blank line.

    Raises:
        PdfEngineError: if ``max_pages`` is invalid or the PDF is unreadable.
    """
    if max_pages < 1:
        raise PdfEngineError("max_pages must be at least 1.")

    reader = _open_reader(pdf_path)
    chunks: list[str] = []
    for index in range(min(max_pages, len(reader.pages))):
        try:
            text = reader.pages[index].extract_text() or ""
        except Exception as exc:  # one bad page shouldn't sink the preview
            logger.warning("Could not extract page %d of '%s': %s", index + 1, pdf_path, exc)
            continue
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            chunks.append(text)
    return "\n\n".join(chunks)


# --------------------------------------------------------------------------- #
# Self-test (works as-is in a Colab cell: no uploads needed)
# --------------------------------------------------------------------------- #
def _make_sample_pdf(path: str, text: str) -> None:
    """Write a tiny valid one-page PDF containing ``text`` (no extra libraries)."""
    stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    with open(path, "wb") as fh:
        fh.write(out)


if __name__ == "__main__":
    import tempfile

    from PIL import Image

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    work = tempfile.mkdtemp(prefix="pdf_engine_test_")
    print(f"Working in: {work}\n")

    # --- Build sample inputs -------------------------------------------------
    pdfs = []
    for name, title in [("chapter10.pdf", "Chapter Ten"), ("chapter2.pdf", "Chapter Two"),
                        ("chapter1.pdf", "Chapter One")]:
        p = os.path.join(work, name)
        _make_sample_pdf(p, title)
        pdfs.append(p)

    # --- Test 1: merge with natural sort + filename bookmarks ----------------
    out1 = os.path.join(work, "merged_auto.pdf")
    print("MERGE (natural order):", merge_pdfs_lossless(pdfs, out1))
    print("  bookmarks:", [o.title for o in PdfReader(out1).outline])

    # --- Test 2: merge with custom order + custom bookmarks ------------------
    out2 = os.path.join(work, "merged_custom.pdf")
    print("MERGE (custom):", merge_pdfs_lossless(pdfs, out2, ["Intro", "Middle", "End"]))
    print("  bookmarks:", [o.title for o in PdfReader(out2).outline])

    # --- Test 3: preview text -------------------------------------------------
    print("\nPREVIEW TEXT:\n", extract_preview_text(out1, max_pages=2))

    # --- Test 4: images -> PDF ------------------------------------------------
    jpg = os.path.join(work, "photo.jpg")
    png = os.path.join(work, "graphic.png")
    Image.new("RGB", (800, 600), (200, 40, 40)).save(jpg, "JPEG", quality=95)
    Image.new("RGB", (640, 480), (40, 80, 200)).save(png, "PNG")
    out3 = os.path.join(work, "images.pdf")
    print("\nIMAGES:", images_to_pdf_lossless([jpg, png], out3))
    with open(jpg, "rb") as a, open(out3, "rb") as b:
        print("  JPEG bytes embedded verbatim:", a.read() in b.read())

    # --- Test 5: alpha-channel PNG (stored losslessly or clear error) --------
    rgba = os.path.join(work, "alpha.png")
    Image.new("RGBA", (320, 240), (40, 200, 80, 128)).save(rgba, "PNG")
    try:
        print("RGBA:", images_to_pdf_lossless([rgba], os.path.join(work, "alpha.pdf")))
    except PdfEngineError as err:
        print("RGBA -> clear error:", err)

    # --- Test 6: error handling ----------------------------------------------
    try:
        merge_pdfs_lossless(["/no/such/file.pdf"], os.path.join(work, "x.pdf"))
    except PdfEngineError as err:
        print("\nExpected error:", err)

    # Colab: to try your own files, call the functions with real paths, e.g.
    #   merge_pdfs_lossless(["/content/a.pdf", "/content/b.pdf"], "/content/out.pdf")
    # then download with: from google.colab import files; files.download("/content/out.pdf")
