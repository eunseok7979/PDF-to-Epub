"""PDF-to-EPUB 파이프라인 - 1.5단계: OCR 교차 검증
stage1(8081, 6조각) 결과를 2차 OCR(8080, ocr_secondary.py)과 맞대어 차이를 찾고,
PDF 텍스트 레이어(스캔 시 만들어진 OCR)를 세 번째 표로 써서 판정한다.
텍스트 레이어가 판단하지 못한 곳만 review_gui.py로 사람에게 묻는다.

흐름:
    python stage1b_crosscheck.py "책.pdf"            # 1) 차이 목록 <책>_review.json + 줄 이미지
    python review_gui.py "<책>_review.json" --out "<책>_decisions.json"   # 2) 사람 판정
    python stage1b_crosscheck.py "책.pdf" --apply    # 3) 판정 반영 → <책>.md

정렬은 SuperTT/winalign.py(앵커 정렬)를 청크별로 쓰고, 차이는 단어(어절) 단위로 나눈다.
3)에서 stage1이 만든 원래 <책>.md는 <책>.stage1.md로 보존한다.
텍스트 레이어가 없는 페이지의 차이는 tl 없이 내보내므로, review_gui가 모두 묻는다.
"""
import argparse
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

import fitz  # PyMuPDF

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent))
from stage1_pdf_to_md import glue_sep, join_chunks, normalize_placeholders  # noqa: E402

DEFAULT_WINALIGN_DIR = Path(__file__).parent.parent / "SuperTT"
ALIGN_W, ALIGN_MULT = 12, 12      # best (w, multiplier) found on 남한산성 samples
TL_MARGIN = 0.02                  # fit gap needed for the text layer to pick a side
MIN_TL_HANGUL = 50                # fewer Hangul chars than this = no usable text layer

isH = lambda c: "가" <= c <= "힣"
H = lambda s: "".join(c for c in s if isH(c))
flat = lambda s: re.sub(r"\s+", " ", s).strip()
CHUNK_RE = re.compile(r"p(\d{4})-p(\d{4})\.md$")


def list_chunks(chunks_dir: Path) -> list[tuple[int, int, Path]]:
    """Non-overlapping chunk files in page order (leftovers from retries are skipped)."""
    found = sorted((int(m[1]), int(m[2]), p) for p in chunks_dir.glob("*.md")
                   if (m := CHUNK_RE.search(p.name)))
    out, last_end = [], 0
    for s, e, p in found:
        if s > last_end:
            out.append((s, e, p))
            last_end = e
    return out


def word_spans(text: str, s: int, e: int) -> list[tuple[str, int, int]]:
    return [(m.group(), s + m.start(), s + m.end()) for m in re.finditer(r"\S+", text[s:e])]


def diff_regions(a: str, b: str, anchors: list[dict]) -> list[tuple[int, int, int, int]]:
    """Gaps between anchors where the texts differ, widened to whole words and merged."""
    def wstart(t, i):
        while i > 0 and not t[i - 1].isspace():
            i -= 1
        return i

    def wend(t, i):
        while i < len(t) and not t[i].isspace():
            i += 1
        return i

    an = sorted({(x["a_raw_start"], x["a_raw_end"], x["b_raw_start"], x["b_raw_end"]) for x in anchors})
    # sentinels so text before the first / after the last anchor is compared too
    # (8081 once dropped a chunk's opening paragraph, and once appended its own note)
    an = [(0, 0, 0, 0)] + an + [(len(a), len(a), len(b), len(b))]
    regions, pa, pb = [], None, None
    for a0, a1, b0, b1 in an:
        if pa is not None and (a0 > pa or b0 > pb):
            if re.sub(r"\s", "", a[pa:a0]) != re.sub(r"\s", "", b[pb:b0]):
                sa, sb = wstart(a, pa), wstart(b, pb)
                ea, eb = wend(a, max(a0, pa)), wend(b, max(b0, pb))
                if regions and sa <= regions[-1][1]:
                    prev = regions.pop()
                    sa, sb = prev[0], prev[2]
                regions.append((sa, ea, sb, eb))
        pa, pb = a1, b1
    return regions


def _char_split(wa, wb):
    """Split a multi-word replace by comparing the words with spaces removed.

    '종이 가 풀 어졌다. 옆드린' vs '종이가 풀려졌다. 엎드린' becomes two small items
    (풀어졌다./풀려졌다. and 엎드린/옆드린) instead of one block that differs mostly in
    spacing. Each piece covers whole 8081 words; the 8080 side is the matching unspaced
    text. Returns None when splitting would not make things smaller.
    """
    sa = "".join(w for w, _, _ in wa)
    sb = "".join(w for w, _, _ in wb)
    if not sb:
        return None
    b_word = [k for k, (w, _, _) in enumerate(wb) for _ in w]  # stripped-b index -> word index
    b_off = [0]
    for w, _, _ in wb:
        b_off.append(b_off[-1] + len(w))
    ops = difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes()

    def to_a(pos):  # stripped-b position -> stripped-a position
        for tag, i1, i2, j1, j2 in ops:
            if tag == "equal" and j1 <= pos <= j2:
                return i1 + (pos - j1)
            if j1 <= pos < j2:
                return i1 if pos == j1 else i2
        return len(sa)

    groups = []  # [first_b_word, last_b_word]
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        k0 = b_word[min(j1, len(b_word) - 1)]
        k1 = b_word[j2 - 1] if j2 > j1 else k0
        if groups and k0 <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], k1)
        else:
            groups.append([k0, k1])
    if not groups or (len(groups) == 1 and groups[0] == [0, len(wb) - 1]):
        return None
    return [(sa[to_a(b_off[k0]):to_a(b_off[k1 + 1])], " ".join(w for w, _, _ in wb[k0:k1 + 1]),
             wb[k0][1], wb[k1][2]) for k0, k1 in groups]


def word_diffs(a: str, b: str, region) -> list[dict]:
    """Word-level differences inside one region. Equal-length replaces split 1:1; other
    multi-word replaces split by a space-insensitive char diff (line-break spacing noise)."""
    sa, ea, sb, eb = region
    wa, wb = word_spans(a, sa, ea), word_spans(b, sb, eb)
    sm = difflib.SequenceMatcher(None, [w for w, _, _ in wa], [w for w, _, _ in wb], autojunk=False)
    ops = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1 > 1:
            ops += [("replace", i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(i2 - i1)]
        elif op != "equal":
            ops.append((op, i1, i2, j1, j2))
    out = []
    for op, i1, i2, j1, j2 in ops:
        pieces = _char_split(wa[i1:i2], wb[j1:j2]) if op == "replace" and max(i2 - i1, j2 - j1) > 1 else None
        if pieces is None:
            ca = " ".join(w for w, _, _ in wa[i1:i2])
            cb = " ".join(w for w, _, _ in wb[j1:j2])
            if j2 > j1:
                bs, be = wb[j1][1], wb[j2 - 1][2]
            else:  # insertion: 8080 has words 8081 lacks
                bs = be = wb[j1][1] if j1 < len(wb) else (wb[-1][2] if wb else sb)
            pieces = [(ca, cb, bs, be)]
        for ca, cb, bs, be in pieces:
            if H(ca) == H(cb) or "IMAGE:" in ca + cb:
                continue  # punctuation/spacing/markup only, or an image placeholder
            out.append(dict(a=ca, b=cb, b_start=bs, b_end=be))
    return out


def fit(ref: str, left: str, cand: str, right: str) -> float:
    """How well left+cand+right matches the best window of the text layer."""
    w = H(left)[-10:] + H(cand) + H(right)[:10]
    if not w or not ref:
        return 0.0
    n = len(w)
    # at a chunk edge there is no context on one side, so a sliding window would let
    # any candidate (even an empty one) fit; pin the window to that end of the page text
    if not H(left):
        return difflib.SequenceMatcher(None, ref[:n], w, autojunk=False).ratio()
    if not H(right):
        return difflib.SequenceMatcher(None, ref[-n:], w, autojunk=False).ratio()
    sm = difflib.SequenceMatcher(None, "", w, autojunk=False)
    best = 0.0
    for i in range(0, max(1, len(ref) - n + 1)):
        sm.set_seq1(ref[i:i + n])  # seq2 (w) stays cached
        r = sm.ratio()
        if r > best:
            best = r
            if r == 1.0:
                break
    return best


FN_REF = re.compile(r"\[\^[^\]\s]+\](?!:)")
FN_DEF = re.compile(r"\[\^[^\]\s]+\]:")


def keep_refs(new: str, old: str) -> str:
    """Carry the footnote references of the replaced 8081 text over to the chosen text.

    Each reference goes after the same number of non-space characters it followed in
    the old text (clipped to the new text), e.g. '베일[^1]은' → chosen '바일은' → '바일[^1]은'."""
    if not FN_REF.search(old) or FN_REF.search(new):
        return new
    out, last = new, None
    for m in reversed(list(FN_REF.finditer(old))):
        n = len(re.sub(r"\s", "", FN_REF.sub("", old[:m.start()])))
        pos, seen = len(out), 0
        for i, c in enumerate(out):
            if seen == n:
                pos = i
                break
            seen += not c.isspace()
        if last is not None:
            pos = min(pos, last)
        out = out[:pos] + m.group() + out[pos:]
        last = pos
    return out


def respace(text: str, like: str) -> str:
    """Put spaces into unspaced text where an aligned, spaced reading has them.

    Some scans' text layers have no spaces at all ('그는그것들을단호히'); borrowing the
    OCR candidate's spacing makes the text layer's reading usable as a choice."""
    bare = like.replace(" ", "")
    gaps = {i for i, k in enumerate(j for j, c in enumerate(like) if c != " ")
            if k > 0 and like[k - 1] == " "}  # index in bare where a space precedes
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, text, bare, autojunk=False).get_opcodes():
        for k in range(i1, i2):
            j = j1 + (k - i1) if tag == "equal" else (j1 if k == i1 else None)
            if j is not None and j in gaps and out:
                out.append(" ")
            out.append(text[k])
    return "".join(out)


class LineCropper:
    """Find a diff on the printed page through the text layer's char boxes.

    All pages of the chunk are searched at once with left context + candidate + right
    context, so a common phrase on the other page ('서날쇠는', '아이는') no longer wins.
    Gives a line crop with the disputed span boxed in red (lines from two pages are
    stacked), and the text layer's own reading of the span, offered as a 3rd choice.
    """

    def __init__(self, doc, out_dir: Path):
        self.doc, self.out_dir, self.cache = doc, out_dir, {}
        out_dir.mkdir(exist_ok=True)

    def chars(self, pg):
        """Chars of a page in reading order: (char, page, line_rect, char_rect, line_no)."""
        if pg not in self.cache:
            out, ln_no = [], 0
            for blk in self.doc[pg - 1].get_text("rawdict")["blocks"]:
                for ln in blk.get("lines", []):
                    ln_no += 1
                    for sp in ln["spans"]:
                        out += [(ch["c"], pg, fitz.Rect(ln["bbox"]), fitz.Rect(ch["bbox"]), ln_no)
                                for ch in sp["chars"]]
            self.cache[pg] = out
        return self.cache[pg]

    def find(self, pages, left, cands, right):
        """Locate the span between left and right context: (allc, c0, c1), span = allc[c0:c1]."""
        allc = [c for pg in pages for c in self.chars(pg)]
        hidx = [i for i, c in enumerate(allc) if isH(c[0])]
        s = "".join(allc[i][0] for i in hidx)
        L, R = H(left)[-8:], H(right)[:8]
        if len(s) < 4 or len(L) + len(R) < 4:
            return None
        best = (0.0, 0, "")
        for cand in cands:
            key = L + H(cand) + R
            sm = difflib.SequenceMatcher(None, "", key, autojunk=False)
            for i in range(0, max(1, len(s) - len(key) + 1)):
                sm.set_seq1(s[i:i + len(key)])
                if sm.real_quick_ratio() <= best[0] or sm.quick_ratio() <= best[0]:
                    continue
                r = sm.ratio()
                if r > best[0]:
                    best = (r, i, key)
        r, i, key = best
        if r < 0.6:
            return None
        # map L's last char and R's first char into the page text via matching blocks
        w0 = max(0, i - 4)
        mb = [m for m in difflib.SequenceMatcher(None, s[w0:i + len(key) + 4], key,
                                                 autojunk=False).get_matching_blocks() if m.size]

        def last_le(k):  # index in s of the last matched key char at or before k
            pos = [w0 + a0 + min(k - b0, n - 1) for a0, b0, n in mb if b0 <= k]
            return max(pos) if pos else i - 1

        def first_ge(k):  # index in s of the first matched key char at or after k
            pos = [w0 + a0 + max(k - b0, 0) for a0, b0, n in mb if b0 + n - 1 >= k]
            return min(pos) if pos else i + len(key)
        hs = last_le(len(L) - 1) + 1 if L else i                       # first Hangul after L
        he = max(first_ge(len(key) - len(R)) if R else i + len(key), hs)  # first Hangul of R
        c0 = hidx[hs - 1] + 1 if hs > 0 else 0
        c1 = hidx[he] if he < len(hidx) else len(allc)
        return allc, c0, c1

    def find_bare(self, pages, cands):
        """Locate a candidate without its context (e.g. a footnote only one OCR read,
        whose context comes from elsewhere on the page)."""
        allc = [c for pg in pages for c in self.chars(pg)]
        hidx = [i for i, c in enumerate(allc) if isH(c[0])]
        s = "".join(allc[i][0] for i in hidx)
        best = (0.0, 0, 0)
        for key in (H(c) for c in cands):
            if len(key) < 4:
                continue
            sm = difflib.SequenceMatcher(None, "", key, autojunk=False)
            for i in range(0, max(1, len(s) - len(key) + 1)):
                sm.set_seq1(s[i:i + len(key)])
                if sm.quick_ratio() > best[0] and sm.ratio() > best[0]:
                    best = (sm.ratio(), i, len(key))
        r, i, n = best
        if r < 0.8:
            return None
        return allc, hidx[i], hidx[min(i + n, len(hidx)) - 1] + 1

    def page_crop(self, name: str, pages) -> str:
        """Last resort: the whole page(s), side by side, when the line can't be found
        (no text layer, or text the layer doesn't have)."""
        from PIL import Image
        tiles = []
        for pg in pages:
            page = self.doc[pg - 1]
            pix = page.get_pixmap(dpi=max(30, int(700 / page.rect.height * 72)))
            tiles.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        out = Image.new("RGB", (sum(t.width for t in tiles) + 16 * (len(tiles) - 1),
                                max(t.height for t in tiles)), "white")
        x = 0
        for t in tiles:
            out.paste(t, (x, 0))
            x += t.width + 16
        path = self.out_dir / f"{name}_page.png"
        out.save(str(path))
        return str(path)

    @staticmethod
    def tl_text(allc, c0, c1):
        """Text layer reading of allc[c0:c1]; line breaks re-joined like chunk joins."""
        segs, cur = [], None
        for c, pg, _, _, ln in allc[c0:c1]:
            if (pg, ln) != cur:
                segs.append("")
                cur = (pg, ln)
            segs[-1] += c
        out = ""
        for t in (re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t)).strip() for t in segs):
            if t:
                out = out + glue_sep(out, t) + t if out else t
        words = out.split()  # drop page numbers / stray marks caught at either end
        while words and not H(words[0]):
            words.pop(0)
        while words and not H(words[-1]):
            words.pop()
        return " ".join(words)

    def crop(self, name: str, found) -> str | None:
        from PIL import Image, ImageDraw
        allc, c0, c1 = found
        lines = {}  # the span's lines plus the line where L ends and the one where R starts
        edge = [j for j in (c0 - 1, c1) if 0 <= j < len(allc)]
        for j in list(range(c0, c1)) + edge:
            _, pg, lr, _, ln = allc[j]
            lines.setdefault((pg, ln), lr)
        if not lines or len(lines) > 4:
            return None
        hit = [(p, cr) for c, p, _, cr, _ in allc[c0:c1] if not c.isspace()]
        if not hit and c0 < len(allc):  # insertion: mark the gap with a thin bar
            _, p, _, cr, _ = allc[c0]
            hit = [(p, fitz.Rect(cr.x0 - 2, cr.y0, cr.x0 + 2, cr.y1))]
        z, tiles = 300 / 72, []
        for pg in sorted({p for p, _ in lines}):
            page = self.doc[pg - 1]
            rect = None
            for (p, _), r in lines.items():
                if p == pg:
                    rect = fitz.Rect(r) if rect is None else rect | r
            rect = fitz.Rect(page.rect.x0 + 10, rect.y0 - 4, page.rect.x1 - 10, rect.y1 + 4)
            pix = page.get_pixmap(dpi=300, clip=rect)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            dr = ImageDraw.Draw(img)
            rows = {}  # one red box per printed line the span touches
            for p, cr in hit:
                if p == pg:
                    k = round(cr.y0 / 3)
                    rows[k] = fitz.Rect(cr) if k not in rows else rows[k] | cr
            for u in rows.values():
                dr.rectangle([(u.x0 - rect.x0) * z - 6, (u.y0 - rect.y0) * z - 4,
                              (u.x1 - rect.x0) * z + 6, (u.y1 - rect.y0) * z + 4],
                             outline=(220, 30, 30), width=5)
            tiles.append(img)
        out = Image.new("RGB", (max(t.width for t in tiles),
                                sum(t.height for t in tiles) + 16 * (len(tiles) - 1)), "white")
        y = 0
        for t in tiles:
            out.paste(t, (0, y))
            y += t.height + 16
        path = self.out_dir / f"{name}.png"
        out.save(str(path))
        return str(path)


def build(pdf: Path, winalign_dir: Path, body=None):
    sys.path.insert(0, str(winalign_dir))
    import winalign  # SuperTT anchor aligner

    stem, base = pdf.stem, pdf.parent
    chunks = list_chunks(base / f"{stem}_chunks")
    ocr2 = base / f"{stem}_ocr2"
    doc = fitz.open(str(pdf))
    cropper = LineCropper(doc, base / f"{stem}_crops")
    items, missing = [], []
    for s, e, path in chunks:
        pages = list(range(s, e + 1))
        if body and (e < body[0] or s > body[1]):
            continue  # design pages outside the body become page images in stage2b
        if not all((ocr2 / f"p{p:04d}.txt").exists() for p in pages):
            missing.append(f"p{s}-{e}")
            continue
        b = path.read_text(encoding="utf-8")
        a = "\n".join((ocr2 / f"p{p:04d}.txt").read_text(encoding="utf-8") for p in pages)
        if not H(a) or not H(b):
            continue
        res = winalign.align(a, b, w=ALIGN_W, multiplier=ALIGN_MULT)
        ref = "".join(H(doc[p - 1].get_text()) for p in pages)
        has_tl = len(ref) >= MIN_TL_HANGUL
        diffs = [d for region in diff_regions(a, b, res["anchors"]) for d in word_diffs(a, b, region)]
        # a passage both OCRs have, only aligned at different spots, shows up as a
        # deletion + insertion of the same text: drop such pairs
        # (or a long passage against a word or two at both spots)
        def long_side(d):
            ha, hb = H(d["a"]), H(d["b"])
            if max(len(ha), len(hb)) >= 20 and min(len(ha), len(hb)) <= 0.3 * max(len(ha), len(hb)):
                return ("a", ha) if len(ha) > len(hb) else ("b", hb)
            return None, ""

        def similar(x, y):
            m = sum(bl.size for bl in difflib.SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks())
            return min(len(x), len(y)) >= 0.5 * max(len(x), len(y)) and m >= 0.8 * min(len(x), len(y))
        sides = [long_side(d) for d in diffs]
        moved = set()
        for i in range(len(diffs)):
            for j in range(i + 1, len(diffs)):
                (si, ti), (sj, tj) = sides[i], sides[j]
                if (si and sj and si != sj and i not in moved and j not in moved and similar(ti, tj)):
                    moved |= {i, j}
        # footnote text the plain 2nd OCR read inline at the bottom of the page, where
        # 8081 made it a footnote definition: not body text
        notes = "".join(H(l) for l in b.splitlines() if FN_DEF.match(l))

        def in_notes(d):
            extra = len(H(d["a"])) - len(H(d["b"]))
            if extra < 15 or not notes:
                return False
            m = sum(bl.size for bl in difflib.SequenceMatcher(None, H(d["a"]), notes,
                                                              autojunk=False).get_matching_blocks())
            return m >= 0.6 * extra
        for k, d in enumerate(diffs):
            if k in moved or FN_DEF.search(d["b"]) or in_notes(d):
                # only 8081 writes footnotes as Markdown; the plain 2nd OCR reads the same
                # note as '2) …' or elsewhere on the page, so a footnote definition is
                # never replaced by it
                continue
            if FN_REF.search(d["b"]):
                if H(FN_REF.sub("", d["b"])) == H(d["a"]):
                    continue  # the only difference is the footnote reference itself
            left, right = b[max(0, d["b_start"] - 60):d["b_start"]], b[d["b_end"]:d["b_end"] + 60]
            it = dict(id=f"{path.stem}_{d['b_start']}", chunk=path.name, page=s, pages=pages,
                      a=d["a"], b=d["b"], left=left, right=right,
                      b_start=d["b_start"], b_end=d["b_end"])
            if has_tl:
                fa, fb = fit(ref, left, d["a"], right), fit(ref, left, d["b"], right)
                it.update(fit_a=round(fa, 3), fit_b=round(fb, 3),
                          tl="8080" if fa > fb + TL_MARGIN else "8081" if fb > fa + TL_MARGIN else "?")
            if it.get("tl", "?") == "?":
                found = (cropper.find(pages, left, [d["a"], d["b"]], right)
                         or cropper.find_bare(pages, [d["a"], d["b"]]))
                it["crop"] = cropper.crop(it["id"], found) if found else None
                if not it["crop"]:
                    it["crop"], it["whole_page"] = cropper.page_crop(it["id"], pages), True
                if found:
                    tlt = cropper.tl_text(*found)
                    if " " not in tlt and " " in (d["b"] or d["a"]):
                        tlt = respace(tlt, d["b"] or d["a"])
                    if H(tlt) and H(tlt) not in (H(d["a"]), H(d["b"])):
                        it["tlt"] = tlt  # the text layer's own reading: a 3rd choice
            items.append(it)
        print(f"  {path.name}: 누적 차이 {len(items)}곳", flush=True)
    out = base / f"{stem}_review.json"
    out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    n_ask = sum(it.get("tl", "?") == "?" for it in items)
    print(f"\n차이 {len(items)}곳 (청크 {len(chunks) - len(missing)}개), 텍스트 레이어 자동 판정 "
          f"{len(items) - n_ask}곳, 사람 검토 {n_ask}곳 → {out.name}")
    if missing:
        print(f"⚠️ 2차 OCR이 없어 건너뛴 청크 {len(missing)}개: {missing[:10]}{' …' if len(missing) > 10 else ''}")


def apply(pdf: Path):
    stem, base = pdf.stem, pdf.parent
    dec_path = base / f"{stem}_decisions.json"
    decisions = json.loads(dec_path.read_text(encoding="utf-8"))
    by_chunk: dict[str, list[dict]] = {}
    for it in decisions:
        # skip undecided items and placeholder answers such as '?' typed when unsure
        if (it.get("final") is not None and it.get("pick") != "8081"
                and not (it.get("pick") == "custom" and not re.search(r"\w", it["final"]))):
            by_chunk.setdefault(it["chunk"], []).append(it)
    fixed_dir = base / f"{stem}_chunks_fixed"
    fixed_dir.mkdir(exist_ok=True)
    parts, n_changed = [], 0
    for s, e, path in list_chunks(base / f"{stem}_chunks"):
        md = path.read_text(encoding="utf-8")
        for it in sorted(by_chunk.get(path.name, []), key=lambda x: -x["b_start"]):
            new = it["final"]
            old = md[it["b_start"]:it["b_end"]]
            if it["b_start"] == it["b_end"] and new:   # insertion
                new = new + " "
            elif new and re.fullmatch(r"#{1,6}|[-*>]|\d+\.", old.strip()):
                # 8081 had only a Markdown marker here (e.g. the '#' of a chapter heading
                # whose preceding page it skipped): put the missing text in its own
                # paragraph before the marker instead of replacing the marker
                new = new + "\n\n" + old
            new = keep_refs(new, old)
            md = md[:it["b_start"]] + new + md[it["b_end"]:]
            n_changed += 1
        md = re.sub(r"[ \t]{2,}", " ", md)
        (fixed_dir / path.name).write_text(md, encoding="utf-8")
        parts.append(normalize_placeholders(md))
    out = base / f"{stem}.md"
    keep = base / f"{stem}.stage1.md"
    if out.exists() and not keep.exists():
        out.rename(keep)
    out.write_text(join_chunks(parts), encoding="utf-8")
    print(f"✅ 판정 반영 {n_changed}곳 → {out.name} (stage1 원본: {keep.name})")


def main():
    ap = argparse.ArgumentParser(description="OCR 교차 검증")
    ap.add_argument("pdf_path", type=Path)
    ap.add_argument("--apply", action="store_true", help="<책>_decisions.json 판정을 반영해 <책>.md 생성")
    ap.add_argument("--body", help="본문 PDF 쪽 범위(예: 6-215): 범위 밖 디자인 쪽은 묻지 않음. "
                    "<책>_book.json에 저장되어 stage2b도 씀")
    ap.add_argument("--winalign-dir", type=Path, default=DEFAULT_WINALIGN_DIR, help="winalign.py가 있는 폴더")
    args = ap.parse_args()
    if args.apply:
        apply(args.pdf_path)
    else:
        body = None
        cfg = args.pdf_path.parent / f"{args.pdf_path.stem}_book.json"
        if args.body:
            from stage2b_structure import body_range
            body = body_range(args.pdf_path, fitz.open(str(args.pdf_path)), args.body)
        elif cfg.exists():
            body = json.loads(cfg.read_text(encoding="utf-8")).get("body")
        build(args.pdf_path, args.winalign_dir, body)


if __name__ == "__main__":
    main()
