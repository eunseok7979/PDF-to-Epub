"""PDF-to-EPUB 파이프라인 - 2.5단계: 책 구조 정리 (본문 범위·목차·표제지)
stage2가 끝난 <책>.md를 PDF와 맞대어 EPUB에 맞는 구조로 고친다.

- 본문 범위: 사람이 PDF 쪽 범위로 알려 준다 (--body 3-384, 또는 처음 실행 때 물어봄).
  범위 앞뒤 쪽(표제지·책날개·뒤표지 같은 디자인 쪽)은 OCR 글 대신 쪽 전체 이미지로 넣는다.
  1쪽은 stage3이 EPUB 표지로 쓰므로 넣지 않는다. 답은 <책>_book.json에 저장해 다시 묻지 않는다.
- 목차: 책에 인쇄된 '차례'가 있으면 그것을 기준으로 쓴다. 차례 항목만 h1(장)으로 올리고
  나머지 h1은 h2로 내린다. 차례 이름과 쪽 안 제목이 다른 항목은 그 쪽의 시작을 찾아
  h1을 끼워 넣는다. 인쇄 쪽 번호와 PDF 쪽 번호의 차이는 찾은 장들로 계산한다.
  차례 쪽 자체는 뺀다 (EPUB 목차가 대신). 차례가 없으면 원고의 제목 단계를 그대로 쓴다.
- 표제지: 본문 앞부분에 제목만 있는 h1(반표제지·속표지 OCR)을 지운다. 앞 디자인 쪽 이미지가
  없으면 판권 쪽의 저자·출판사로 속표지를 만든다. 판권 쪽 제목은 '판권'으로 바꾼다.

사용법:
    python stage2b_structure.py "책이름.pdf"                 # 본문 범위를 물어봄 (저장된 값이 있으면 사용)
    python stage2b_structure.py "책이름.pdf" --body 3-384
결과: <책>.md를 고쳐 쓴다. 입력은 언제나 <책>.stage2.md(처음 실행 때 만든 사본)라 몇 번을 돌려도 같다.
"""
import argparse
import difflib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

H = lambda s: "".join(c for c in s if "가" <= c <= "힣")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
TOC_TITLE = re.compile(r"^(차\s*례|목\s*차|contents|table of contents)$", re.I)
MIN_TL = 20  # Hangul chars below this = page has no usable text layer


def similar(a: str, b: str) -> float:
    a, b = re.sub(r"[\s*#]+", "", a), re.sub(r"[\s*#]+", "", b)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def sections(lines):
    """(start, end) line ranges of h1 sections."""
    starts = [i for i, l in enumerate(lines) if re.match(r"^#\s", l)]
    return [(s, (starts[k + 1] if k + 1 < len(starts) else len(lines))) for k, s in enumerate(starts)]


# ── 본문 범위 ─────────────────────────────────────────
def guess_body(doc) -> tuple[int, int]:
    """First/last page with a usable text layer: a starting suggestion for the human."""
    has = [len(H(doc[p].get_text())) >= MIN_TL for p in range(len(doc))]
    if not any(has):
        return 1, len(doc)
    return has.index(True) + 1, len(has) - has[::-1].index(True)


def body_range(pdf: Path, doc, arg: str | None) -> tuple[int, int]:
    cfg_path = pdf.parent / f"{pdf.stem}_book.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if arg:
        text = arg
    elif "body" in cfg:
        print(f"본문 범위: p{cfg['body'][0]}~p{cfg['body'][1]} ({cfg_path.name}에서)")
        return tuple(cfg["body"])
    else:
        g = guess_body(doc)
        hint = f"{g[0]}-{g[1]}"
        if sys.stdin.isatty():
            print(f"PDF {len(doc)}쪽. 본문(글로 옮길 부분)이 몇 쪽부터 몇 쪽까지인가요?")
            print("  앞뒤의 표지·표제지·책날개·뒤표지 같은 디자인 쪽은 이미지로 들어갑니다.")
            text = input(f"  범위 [Enter = {hint}, 텍스트 레이어 기준 추정]: ").strip() or hint
        else:
            print(f"⚠️ 본문 범위를 받지 못해 추정값 {hint}을 씁니다 (--body로 지정 가능)")
            text = hint
    m = re.fullmatch(r"\s*(\d+)\s*[-~]\s*(\d+)\s*", text)
    if not m:
        sys.exit(f"오류: 본문 범위는 '3-384' 형식으로 주세요: {text!r}")
    rng = (max(1, int(m.group(1))), min(len(doc), int(m.group(2))))
    cfg["body"] = list(rng)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return rng


# ── 인쇄된 차례 ───────────────────────────────────────
def parse_printed_toc(lines):
    """Entries [(title, printed_page)] from the '차례' section, and its line range.

    Handles '눈보라-9 언 강-21', '눈보라 ······ 9', '눈보라 9', and a title and its page
    on separate lines. A bare number right after some title words is taken as its page."""
    for s, e in sections(lines):
        # the heading may carry the running head too ('차례 | 책 제목')
        if not any(TOC_TITLE.match(p.strip("* ")) for p in HEADING.match(lines[s]).group(2).split("|")):
            continue
        rows = []
        for l in lines[s + 1:e]:
            l = re.sub(r"<[^>]+>|\*\*|\|", " ", l)
            l = re.sub(r"[.·…‥_]{2,}", " ", l)                        # dot leaders
            l = re.sub(r"(?<=\S)[-–—](\d{1,4})(?=\s|$)", r" \1", l)    # 눈보라-9
            l = re.sub(r"^\s*[-*+]\s+", "", l).strip()                  # list bullets
            if not l:
                continue
            if re.fullmatch(r"[-–—\s]*\d{1,4}", l) and rows:            # page on its own line
                rows[-1] += " " + l
            else:
                rows.append(l)
        # read line by line: a page number must follow title words on the same line, so a
        # leading number is a chapter number ('2 스피노자의 철학…'), and a line without a
        # page number (an author line under an entry) is not an entry
        entries = []
        for row in rows:
            words = []
            for tok in row.split():
                tok = tok.strip("-–—")
                if re.fullmatch(r"\d{1,4}", tok) and words:
                    entries.append((" ".join(words).strip(" ·:"), int(tok)))
                    words = []
                elif tok:
                    words.append(tok)
        entries = [x for x in entries if re.search(r"[가-힣A-Za-z]", x[0])]
        return entries, (s, e)
    return [], None


class PageLocator:
    """Find where a PDF page starts in the Markdown, via its text layer (or the 2nd OCR)."""

    def __init__(self, doc, lines, ocr2_dir: Path):
        self.doc, self.ocr2 = doc, ocr2_dir
        self.hidx = [(i, c) for i, l in enumerate(lines) for c in l if "가" <= c <= "힣"]
        self.s = "".join(c for _, c in self.hidx)

    def page_text(self, pg):
        t = self.doc[pg - 1].get_text()
        if len(H(t)) < MIN_TL and (self.ocr2 / f"p{pg:04d}.txt").exists():
            t = (self.ocr2 / f"p{pg:04d}.txt").read_text(encoding="utf-8")
        return t

    def _k(self, line):
        return next((k for k, (i, _) in enumerate(self.hidx) if i >= line), len(self.s))

    def line_of(self, pg, lo_line=0, hi_line=None):
        if not 1 <= pg <= len(self.doc):
            return None
        # the page's opening, with and without its first line (a running head that the
        # manuscript no longer has), from the text layer and from the 2nd OCR
        texts = [self.doc[pg - 1].get_text()]
        if (self.ocr2 / f"p{pg:04d}.txt").exists():
            texts.append((self.ocr2 / f"p{pg:04d}.txt").read_text(encoding="utf-8"))
        keys = []
        for t in texts:
            ls = [l for l in t.splitlines() if H(l)]
            keys += [H("".join(ls))[:20], H("".join(ls[1:]))[:20]]
        keys = [k for k in dict.fromkeys(keys) if len(k) >= 6]
        lo = self._k(lo_line)
        hi = len(self.s) if hi_line is None else self._k(hi_line)
        best = (0.0, None)
        for key in keys:
            sm = difflib.SequenceMatcher(None, "", key, autojunk=False)
            for k in range(lo, max(lo + 1, hi - len(key) + 1)):
                sm.set_seq1(self.s[k:k + len(key)])
                if sm.real_quick_ratio() <= best[0] or sm.quick_ratio() <= best[0]:
                    continue
                r = sm.ratio()
                if r > best[0]:
                    best = (r, k)
        return self.hidx[best[1]][0] if best[1] is not None and best[0] >= 0.7 else None


def opening_of(lines, i, floor=0):
    """Back up from line i over the headings, images and blank lines a page opens with."""
    while i > floor and (not lines[i - 1].strip() or lines[i - 1].strip() == "---"
                         or HEADING.match(lines[i - 1]) or lines[i - 1].startswith("![")):
        i -= 1
    return i


def page_offset(doc, toc, matched) -> int:
    """PDF page minus printed page, from TOC entries already found as headings: the
    heading text should sit near the top of its PDF page's text layer."""
    votes = Counter()
    for name, printed in matched:
        near = range(max(1, printed - 40), min(len(doc), printed + 40) + 1)
        for pg in sorted(near, key=lambda p: abs(p - printed)):  # nearest first: a short name
            # ('스피노자') can also be in an earlier page's title or running head
            top = " ".join(doc[pg - 1].get_text().strip().split("\n")[:3])
            if H(name) and H(name) in H(top):
                votes[pg - printed] += 1
                break
    if not votes:
        return 0
    off, n = votes.most_common(1)[0]
    print(f"인쇄 쪽 번호 + {off} = PDF 쪽 ({n}/{len(matched)}개 장으로 확인)")
    return off


def page_images(doc, pages, img_dir, label):
    out = []
    for pg in pages:
        fn = f"p{pg:03d}_page.jpg"
        doc[pg - 1].get_pixmap(dpi=150).save(str(img_dir / fn), jpg_quality=85)
        out += [f"![{label} p{pg}]({img_dir.name}/{fn})", ""]
    return out


def main():
    ap = argparse.ArgumentParser(description="책 구조 정리 (본문 범위·목차·표제지)")
    ap.add_argument("pdf_path")
    ap.add_argument("--body", help="본문 PDF 쪽 범위, 예: 3-384 (처음 한 번만, 이후 저장값 사용)")
    args = ap.parse_args()
    pdf = Path(args.pdf_path)
    md_path, src = pdf.with_suffix(".md"), pdf.with_suffix(".stage2.md")
    if not src.exists():
        shutil.copy(md_path, src)
    stem = pdf.stem
    author, title = stem.split(" - ", 1) if " - " in stem else ("", stem)
    doc = fitz.open(str(pdf))
    lines = src.read_text(encoding="utf-8").split("\n")
    img_dir = pdf.parent / f"{stem}_images"
    img_dir.mkdir(exist_ok=True)
    ocr2 = pdf.parent / f"{stem}_ocr2"

    # ── 1. body range: pages outside it become page images, their OCR text goes
    b0, b1 = body_range(pdf, doc, args.body)
    front_pages, back_pages = list(range(2, b0)), list(range(b1 + 1, len(doc) + 1))
    loc = PageLocator(doc, lines, ocr2)
    cut_hi = len(lines)
    if back_pages:
        i = loc.line_of(back_pages[0], lo_line=int(len(lines) * 0.5))
        if i is None:
            print(f"⚠️ p{back_pages[0]}의 시작을 원고에서 찾지 못해 뒤쪽 글은 그대로 둡니다")
        else:
            cut_hi = opening_of(lines, i)
    cut_lo = 0
    if b0 > 1:
        i = loc.line_of(b0, hi_line=cut_hi)
        if i is None:
            print(f"⚠️ 본문 첫 쪽 p{b0}의 시작을 원고에서 찾지 못해 앞쪽 글은 그대로 둡니다")
        else:
            cut_lo = opening_of(lines, i)
    dropped = lines[:cut_lo] + lines[cut_hi:]
    for ref in re.findall(r"\]\(([^)]+)\)", "\n".join(dropped)):  # crops now covered by page images
        f = pdf.parent / ref
        if f.parent == img_dir and f.exists():
            f.unlink()
    # the printed TOC is read before the cut: it may sit on a front page that is kept
    # only as a page image, and its entries still give the chapters
    toc, toc_range = parse_printed_toc(lines)
    if toc_range:
        toc_range = ((toc_range[0] - cut_lo, toc_range[1] - cut_lo)
                     if cut_lo <= toc_range[0] and toc_range[1] <= cut_hi else None)
    lines = lines[cut_lo:cut_hi]
    print(f"본문 p{b0}~p{b1}: 앞 {cut_lo}줄·뒤 {len(dropped) - cut_lo}줄의 OCR 글 제외, "
          f"쪽 이미지 앞 {len(front_pages)}장·뒤 {len(back_pages)}장")

    # ── 2. chapters
    heads = [(i, HEADING.match(l)) for i, l in enumerate(lines) if HEADING.match(l)]
    promote, insert = {}, {}
    if toc:
        toc.sort(key=lambda x: x[1])
        print(f"인쇄된 차례 {len(toc)}항목")
        # pass 1: entries whose title is a heading in the text, in page order
        cursor, matched, unmatched = 0, [], []
        for name, pg in toc:
            cand = [(i, m) for i, m in heads if i >= cursor and i not in promote
                    and not (toc_range and toc_range[0] <= i < toc_range[1])
                    and similar(name, m.group(2)) >= 0.75]
            if cand:
                i, m = cand[0]  # the first good match after the previous chapter
                promote[i] = m.group(2)
                matched.append((m.group(2), pg))
                cursor = i + 1
            else:
                unmatched.append((name, pg, cursor))
        # pass 2: the rest by page position (printed page + offset)
        off = page_offset(doc, toc, matched)
        loc = PageLocator(doc, lines, ocr2)  # lines were cut above
        for name, pg, lo in unmatched:
            hi = min([i for i in promote if i > lo], default=len(lines))
            i = loc.line_of(pg + off, lo_line=lo, hi_line=hi)
            if i is None:
                print(f"  ⚠️ '{name}'(인쇄 {pg}쪽) 위치를 찾지 못함")
                continue
            i = opening_of(lines, i, floor=lo)
            while i < len(lines) and lines[i].strip() in ("", "---"):
                i += 1
            insert[i] = name
            print(f"  '{name}'(인쇄 {pg}쪽): 쪽 안 제목이 달라 장 제목을 끼워 넣음 → {lines[i][:30]}")
    elif not any(len(m.group(1)) == 1 for _, m in heads) and heads:
        print("인쇄된 차례 없음, h1도 없음: 제목을 한 단계씩 올립니다")
    else:
        print("인쇄된 차례 없음: 원고의 h1을 그대로 장으로 씁니다")
    shift_up = not toc and heads and not any(len(m.group(1)) == 1 for _, m in heads)
    first_ch = min(list(promote) + list(insert)) if (promote or insert) else 0

    # ── 3. front matter, colophon, dividers
    colophon = next((s for s, e in sections(lines)
                     if re.search(r"ISBN|펴낸곳|발행일|Copyright|©", "\n".join(lines[s:e]))
                     and s > len(lines) * 0.5), None)
    publisher = ""
    if colophon is not None:
        m = re.search(r"(?:펴낸곳|출판사|Publisher)[^\n]*?(?:도서출판\s*)?\**([가-힣A-Za-z][가-힣A-Za-z ]*?)\**\s*$",
                      "\n".join(lines[colophon:colophon + 20]), re.M)
        publisher = m.group(1) if m else ""

    skip = set(range(*toc_range)) if toc_range else set()
    for s, e in sections(lines):  # half-title / title page OCR: title heading + a short line or two
        if (s < max(first_ch, 1) or not toc) and similar(HEADING.match(lines[s]).group(2), title) >= 0.8 \
                and s < len(lines) * 0.2:
            skip |= set(range(s, e)) if len(H("".join(lines[s + 1:e]))) <= 40 else {s}
    k = next((i for i, l in enumerate(lines) if l.startswith("#")), len(lines))
    if len(H("".join(lines[:k]))) <= 40:  # stray short text before the first heading
        skip |= set(range(k))

    # a divider page right after a chapter heading that only lists the sections to come
    names = [n for n, _ in toc] + [m.group(2) for _, m in heads]
    for i in sorted(promote):
        j, listed = i + 1, []
        while j < len(lines) and (not lines[j].strip() or HEADING.match(lines[j])
                                  or re.fullmatch(r"\*\*[^*]+\*\*", lines[j].strip())):
            if lines[j].strip():
                listed.append(j)
            j += 1
        later = [n for n in names if similar(n, promote[i]) < 0.9]
        hits = [x for x in listed if max((similar(lines[x], n) for n in later), default=0) >= 0.75]
        if len(listed) >= 2 and len(hits) == len(listed) and j < len(lines):
            skip |= set(listed)
            print(f"  '{promote[i]}' 뒤의 간지 목록 {len(listed)}줄 제거")

    # ── 4. write
    if front_pages:
        out = [f"# {title}", ""] + page_images(doc, front_pages, img_dir, "앞부분")
    else:
        out = [f"# {title}", "", '<div style="text-align: center;">',
               f"<p><strong>{title}</strong></p>"] + ([f"<p>{author}</p>"] if author else []) \
            + ([f"<p>{publisher}</p>"] if publisher else []) + ["</div>", ""]
    n_demote = 0
    for i, l in enumerate(lines):
        if i in skip:
            continue
        if i in insert:
            out += [f"# {insert[i]}", ""]
        m = HEADING.match(l)
        if m and i in promote:
            l = f"# {promote[i]}"
        elif m and i == colophon:
            l = "# 판권"
        elif m and shift_up:
            l = "#" * max(1, len(m.group(1)) - 1) + " " + m.group(2)
        elif m and toc and i >= first_ch and len(m.group(1)) == 1:
            l = "## " + m.group(2)
            n_demote += 1
        out.append(l)
    if back_pages:
        out += ["", "# 뒤표지", ""] + page_images(doc, back_pages, img_dir, "뒷부분")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"
    md_path.write_text(text, encoding="utf-8")
    chapters = [HEADING.match(l).group(2) for l in text.split("\n") if re.match(r"^#\s", l)]
    print(f"장(h1) {len(chapters)}개, 내린 제목 {n_demote}개 → {md_path.name} (입력: {src.name})")
    print("  " + " / ".join(chapters))


if __name__ == "__main__":
    main()
