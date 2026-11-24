"""
PDF-to-EPUB 파이프라인 - 3단계: Markdown → EPUB3
stage2가 만든 이미지 링크 포함 마크다운을 EPUB으로 변환합니다.

- `# ` (h1) 제목 기준으로 챕터 분할, 목차(TOC) 자동 생성
- 이미지를 EPUB 내부(images/)로 복사, 경로의 따옴표/공백 등 정리
- 파일명 "저자 - 제목.md" 규칙에서 메타데이터 추론 (--title/--author로 덮어쓰기 가능)
- --cover 미지정 시 같은 이름의 PDF 1페이지를 표지로 렌더링

사용법:
    python stage3_md_to_epub.py "책이름.md"
    python stage3_md_to_epub.py "책이름.md" --title "혁명의 맛" --author "가쓰미 요이치"
    python stage3_md_to_epub.py "책이름.md" --cover cover.png
"""
import argparse
import re
import sys
import uuid
from pathlib import Path
from urllib.parse import unquote

import markdown
from ebooklib import epub

# Windows 콘솔(cp949)에서 이모지 출력 크래시 방지
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── 설정 ──────────────────────────────────────────────
CSS = """\
body {
  font-family: serif;
  line-height: 1.6;
  margin: 1em 2em;
}
h1, h2, h3, h4, h5, h6 {
  font-weight: bold;
  margin-top: 1.4em;
  margin-bottom: 0.4em;
}
p { margin: 0.5em 0; text-indent: 1em; }
img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 1em auto;
}
em.caption, p.caption { text-align: center; text-indent: 0; font-size: 0.9em; color: #444; }
.footnote { font-size: 0.85em; border-top: 1px solid #aaa; margin-top: 2em; padding-top: 0.5em; }
blockquote { margin: 1em 2em; color: #333; }
"""

MD_EXTENSIONS = ["footnotes", "tables", "sane_lists"]


def infer_metadata(md_path: Path) -> tuple[str, str]:
    """'저자 - 제목' 파일명 규칙에서 (title, author) 추론"""
    stem = md_path.stem
    if " - " in stem:
        author, title = stem.split(" - ", 1)
        return title.strip(), author.strip()
    return stem, ""


def clean_image_path(raw: str) -> str:
    """이미지 경로에서 따옴표, 공백, URL 인코딩 정리"""
    path = unquote(raw.strip())
    path = path.strip("\"'“”‘’")
    return path.strip()


def collect_images(md_text: str, base_dir: Path) -> tuple[str, dict[str, Path]]:
    """마크다운의 이미지 링크를 EPUB 내부 경로로 재작성하고,
    {epub 내부 경로: 실제 파일 경로} 매핑을 반환"""
    mapping: dict[str, Path] = {}
    missing: list[str] = []

    def repl(m: re.Match) -> str:
        alt, raw_path = m.group(1), m.group(2)
        src = clean_image_path(raw_path)
        real = base_dir / src
        if not real.exists():
            missing.append(src)
            return m.group(0)
        internal = f"images/{real.name}"
        mapping[internal] = real
        return f"![{alt}]({internal})"

    updated = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl, md_text)

    if missing:
        print(f"⚠️ 찾을 수 없는 이미지 {len(missing)}개 (링크 유지됨):")
        for s in missing:
            print(f"   - {s}")
    return updated, mapping


def split_chapters(md_text: str) -> list[tuple[str, str]]:
    """h1(#) 기준으로 (챕터제목, 마크다운) 리스트 반환.
    첫 h1 이전 내용은 '시작하며' 챕터로."""
    lines = md_text.split("\n")
    chapters: list[tuple[str, list[str]]] = []
    current_title = None
    current_lines: list[str] = []

    for line in lines:
        m = re.match(r"^#\s+(.+)$", line)
        if m:
            if current_lines or current_title is not None:
                chapters.append((current_title or "", current_lines))
            current_title = m.group(1).strip()
            current_lines = [line]
        else:
            current_lines.append(line)
    chapters.append((current_title or "", current_lines))

    result = []
    for title, chunk_lines in chapters:
        body = "\n".join(chunk_lines).strip()
        if not body:
            continue
        result.append((title or "시작하며", body))
    return result


def render_cover(md_path: Path, dpi: int = 150) -> bytes | None:
    """같은 이름의 PDF 1페이지를 표지 이미지로 렌더링"""
    pdf_path = md_path.with_suffix(".pdf")
    if not pdf_path.exists():
        return None
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        page = doc[0]
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72))
        data = pix.tobytes("jpeg")
        doc.close()
        return data
    except Exception as e:
        print(f"⚠️ 표지 렌더링 실패: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Markdown → EPUB3")
    parser.add_argument("md_path", help="마크다운 파일 경로")
    parser.add_argument("--title", help="책 제목 (기본: 파일명에서 추론)")
    parser.add_argument("--author", help="저자 (기본: 파일명에서 추론)")
    parser.add_argument("--language", default="ko", help="언어 코드 (기본: ko)")
    parser.add_argument("--cover", help="표지 이미지 경로 (기본: 같은 이름의 PDF 1페이지)")
    parser.add_argument("-o", "--output", help="출력 EPUB 경로 (기본: 같은 이름 .epub)")
    args = parser.parse_args()

    md_path = Path(args.md_path)
    if not md_path.exists():
        print(f"오류: 파일을 찾을 수 없습니다: {md_path}")
        sys.exit(1)

    inferred_title, inferred_author = infer_metadata(md_path)
    title = args.title or inferred_title
    author = args.author or inferred_author
    output_path = Path(args.output) if args.output else md_path.with_suffix(".epub")

    print(f"제목: {title}")
    print(f"저자: {author or '(없음)'}")

    md_text = md_path.read_text(encoding="utf-8")

    # 1. 이미지 수집 및 경로 재작성
    md_text, image_map = collect_images(md_text, md_path.parent)
    print(f"이미지: {len(image_map)}개")

    # 2. 챕터 분할
    chapters = split_chapters(md_text)
    print(f"챕터: {len(chapters)}개")
    for t, _ in chapters:
        print(f"  - {t}")

    # 3. EPUB 조립
    book = epub.EpubBook()
    book.set_identifier(str(uuid.uuid4()))
    book.set_title(title)
    book.set_language(args.language)
    if author:
        book.add_author(author)

    css_item = epub.EpubItem(
        uid="style", file_name="styles/book.css",
        media_type="text/css", content=CSS.encode("utf-8"),
    )
    book.add_item(css_item)

    # 표지
    cover_data = None
    if args.cover:
        cover_file = Path(args.cover)
        if cover_file.exists():
            cover_data = cover_file.read_bytes()
        else:
            print(f"⚠️ 표지 파일 없음: {cover_file}")
    else:
        cover_data = render_cover(md_path)
    if cover_data:
        book.set_cover("cover.jpg", cover_data)
        print("표지: 추가됨")

    # 이미지 아이템
    for internal, real in image_map.items():
        suffix = real.suffix.lower()
        media_type = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"
        book.add_item(epub.EpubItem(
            uid=f"img-{real.stem}", file_name=internal,
            media_type=media_type, content=real.read_bytes(),
        ))

    # 챕터 XHTML
    chapter_items = []
    for idx, (chap_title, chap_md) in enumerate(chapters, start=1):
        html = markdown.markdown(chap_md, extensions=MD_EXTENSIONS)
        item = epub.EpubHtml(
            uid=f"chap{idx:03d}",
            title=chap_title,
            file_name=f"chap{idx:03d}.xhtml",
            lang=args.language,
        )
        item.set_content(
            f'<html xmlns="http://www.w3.org/1999/xhtml"><head>'
            f'<title>{chap_title}</title>'
            f'<link rel="stylesheet" type="text/css" href="styles/book.css"/>'
            f'</head><body>{html}</body></html>'
        )
        item.add_item(css_item)
        book.add_item(item)
        chapter_items.append(item)

    # TOC / spine
    book.toc = [epub.Link(it.file_name, it.title, it.id) for it in chapter_items]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["cover", "nav"] if cover_data else ["nav"]
    book.spine += chapter_items

    epub.write_epub(str(output_path), book, {})
    size_kb = output_path.stat().st_size / 1024
    print(f"\n✅ 완료: {output_path} ({size_kb:,.0f} KB)")


if __name__ == "__main__":
    main()
