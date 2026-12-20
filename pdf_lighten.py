#!/usr/bin/env python3
"""保管庫大型PDF軽量化: 画像XObject差し替え方式。
本文=適応的二値化+JBIG2 generic / 表紙カラー / 中間階調・色頁=JPEG q80。
テキスト層・ラベル・しおり保持。"""
import fitz, io, json, os, subprocess, sys, hashlib
import numpy as np
from PIL import Image

JBIG2 = os.environ.get("JBIG2_BIN", "jbig2")

def adaptive_binarize(gray: np.ndarray, win=51, offset=18) -> np.ndarray:
    # integral image local mean
    g = gray.astype(np.float64)
    pad = win // 2
    gp = np.pad(g, pad, mode='edge')
    ii = gp.cumsum(0).cumsum(1)
    ii = np.pad(ii, ((1,0),(1,0)), mode='constant')
    h, w = gray.shape
    s = (ii[win:win+h, win:win+w] - ii[0:h, win:win+w]
         - ii[win:win+h, 0:w] + ii[0:h, 0:w])
    mean = s / (win*win)
    return (gray < (mean - offset)).astype(np.uint8)  # 1=ink

def jbig2_encode(ink: np.ndarray) -> bytes:
    # ink 1 -> black(0), paper -> white(255), 1-bit PNG
    img = Image.fromarray(((1-ink)*255).astype(np.uint8)).convert('1')
    buf = io.BytesIO(); img.save(buf, format='PNG')
    p = subprocess.run([JBIG2, '-p', '-'], input=buf.getvalue(),
                       capture_output=True)
    if p.returncode != 0 or not p.stdout:
        # stdin may not be supported; use temp file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            f.write(buf.getvalue()); tmp=f.name
        p = subprocess.run([JBIG2, '-p', tmp], capture_output=True)
        os.unlink(tmp)
    return p.stdout

def snapshot(doc):
    toc = [(l,t,pg) for l,t,pg,*_ in doc.get_toc(simple=True)]
    labels = []
    for i in range(doc.page_count):
        try: labels.append(doc[i].get_label())
        except Exception: labels.append("")
    hashes = [hashlib.sha256(doc[i].get_text().encode()).hexdigest()
              for i in range(doc.page_count)]
    return dict(pages=doc.page_count, toc=toc, labels=labels, hashes=hashes)

def process(inp, outp):
    doc = fitz.open(inp)
    before = snapshot(doc)
    # map xref -> first page
    xref_page = {}
    for pno in range(doc.page_count):
        for img in doc[pno].get_images(full=True):
            xref_page.setdefault(img[0], pno)
    stats = dict(jbig2=0, jpeg_color=0, jpeg_gray=0, skipped=0, kept=0)
    for xref, pno in xref_page.items():
        try:
            info = doc.extract_image(xref)
        except Exception:
            stats['skipped'] += 1; continue
        if info.get('smask'):
            stats['skipped'] += 1; continue
        w, h = info['width'], info['height']
        if w < 300 or h < 300:
            stats['kept'] += 1; continue
        try:
            pix = fitz.Pixmap(doc, xref)
            if pix.alpha:
                pix = fitz.Pixmap(pix, 0)
            if pix.n > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            mode = 'RGB' if pix.n == 3 else 'L'
            im = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
        except Exception:
            stats['skipped'] += 1; continue
        # stats on thumbnail
        thumb = im.convert('RGB').resize((200, max(1,int(200*im.height/im.width))))
        arr = np.asarray(thumb).astype(int)
        gray_t = arr.mean(axis=2)
        midtone = float(((gray_t > 60) & (gray_t < 200)).mean())
        sat = float((arr.max(axis=2) - arr.min(axis=2)).mean())
        orig_len = len(info['image'])
        is_cover = (pno == 0)
        try:
            if not is_cover and midtone < 0.10 and sat < 12:
                gray = np.asarray(im.convert('L'))
                ink = adaptive_binarize(gray)
                data = jbig2_encode(ink)
                if not data or len(data) >= orig_len:
                    stats['kept'] += 1; continue
                doc.update_stream(xref, data, new=0, compress=0)
                doc.xref_set_key(xref, "Filter", "/JBIG2Decode")
                doc.xref_set_key(xref, "ColorSpace", "/DeviceGray")
                doc.xref_set_key(xref, "BitsPerComponent", "1")
                doc.xref_set_key(xref, "DecodeParms", "null")
                doc.xref_set_key(xref, "SMask", "null")
                stats['jbig2'] += 1
            else:
                use_color = is_cover or sat >= 12
                out_im = im.convert('RGB') if use_color else im.convert('L')
                buf = io.BytesIO()
                out_im.save(buf, format='JPEG', quality=80)
                data = buf.getvalue()
                if len(data) >= orig_len:
                    stats['kept'] += 1; continue
                doc.update_stream(xref, data, new=0, compress=0)
                doc.xref_set_key(xref, "Filter", "/DCTDecode")
                doc.xref_set_key(xref, "ColorSpace",
                                 "/DeviceRGB" if use_color else "/DeviceGray")
                doc.xref_set_key(xref, "BitsPerComponent", "8")
                doc.xref_set_key(xref, "DecodeParms", "null")
                doc.xref_set_key(xref, "SMask", "null")
                stats['jpeg_color' if use_color else 'jpeg_gray'] += 1
        except Exception as e:
            stats['skipped'] += 1
            print(f"xref {xref} skip: {e}", file=sys.stderr)
    doc.save(outp, garbage=4, deflate=True)
    doc.close()
    # verify
    d2 = fitz.open(outp)
    after = snapshot(d2)
    # render sample diff
    d1 = fitz.open(inp)
    idx = sorted({0, d1.page_count//2, d1.page_count-1})
    diffs = []
    for i in idx:
        a = np.frombuffer(d1[i].get_pixmap(dpi=80).samples, dtype=np.uint8).astype(int)
        b = np.frombuffer(d2[i].get_pixmap(dpi=80).samples, dtype=np.uint8).astype(int)
        if a.shape == b.shape:
            diffs.append(float(np.abs(a-b).mean()))
    d1.close(); d2.close()
    ok = (before['pages'] == after['pages'] and before['toc'] == after['toc']
          and before['labels'] == after['labels']
          and before['hashes'] == after['hashes'])
    return dict(stats=stats, verify_ok=ok, pages=before['pages'],
                toc=len(before['toc']), render_diff=diffs,
                in_size=os.path.getsize(inp), out_size=os.path.getsize(outp))

if __name__ == '__main__':
    r = process(sys.argv[1], sys.argv[2])
    print(json.dumps(r, ensure_ascii=False))
