# pdf-lighten

Scanned-book PDF image recompression: adaptive binarization + JBIG2 generic for text pages, JPEG q80 for color/mid-tone pages. Preserves text layer, page labels, and bookmarks; verifies them after processing.

## Usage

```sh
pip install PyMuPDF numpy Pillow
# install jbig2enc so `jbig2` is on PATH (or set JBIG2_BIN)
python3 pdf_lighten.py input.pdf output.pdf
```

JBIG2 symbol-lossy mode is never used. Keep the original file; check `verify_ok` in the JSON output.

## Test

```sh
python3 -m pytest tests/
```
