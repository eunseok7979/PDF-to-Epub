"""PDF-to-EPUB 파이프라인 - 0단계: 낱장 이미지 폴더 → PDF
스캔 결과가 PDF가 아니라 쪽마다 한 장씩인 이미지(PNG/JPG 등)일 때, 이를 PDF 하나로 묶어
stage1부터 그대로 쓸 수 있게 한다. 이미지 한 장 = PDF 한 쪽.

- 순서: 파일 이름의 숫자 순서 (0001.png, 0002.png ... / 1.png, 2.png, 10.png 도 숫자 기준).
- 쪽 크기: 이미지에 DPI 정보가 있으면 그것으로, 없으면 --dpi(기본 300)로 계산한다.
  stage1·stage2가 300 DPI로 렌더링하므로, 실제 스캔 DPI와 맞으면 원본 화질 그대로 들어간다.
- 이미지는 다시 압축하지 않고 그대로 넣는다.
- 이렇게 만든 PDF에는 텍스트 레이어가 없다: stage1b는 차이를 거의 모두 사람에게 묻고,
  stage2b의 목차 찾기는 텍스트 레이어 없이 동작해야 한다.

사용법:
    python images_to_pdf.py "스캔폴더" -o "runs/책이름/저자 - 제목.pdf"
    python images_to_pdf.py "스캔폴더" -o "저자 - 제목.pdf" --dpi 400
"""
import argparse
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
DEFAULT_DPI = 300


def natural_key(path: Path):
    """Sort key that compares digit runs as numbers (2 < 10)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def image_dpi(img: Image.Image, fallback: int) -> float:
    """DPI stored in the image file, or the fallback when missing or implausible."""
    dpi = img.info.get("dpi")
    if dpi:
        try:
            x = float(dpi[0])
        except (TypeError, ValueError, IndexError):
            x = 0
        # Many tools write 72 or 96 as a meaningless default; only trust scan-like values.
        if 150 <= x <= 1200:
            return x
    return float(fallback)


def build_pdf(folder: Path, out: Path, fallback_dpi: int) -> int:
    files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                   key=natural_key)
    if not files:
        raise SystemExit(f"이미지가 없습니다: {folder}")

    doc = fitz.open()
    for i, path in enumerate(files, 1):
        with Image.open(path) as img:
            w_px, h_px = img.size
            dpi = image_dpi(img, fallback_dpi)
            needs_convert = path.suffix.lower() in {".tif", ".tiff", ".bmp", ".webp"} \
                or img.mode not in ("RGB", "L", "1", "P", "RGBA", "LA")
            data = None
            if needs_convert:
                # Formats PyMuPDF may not embed directly: re-save losslessly as PNG.
                import io
                buf = io.BytesIO()
                img.convert("RGB").save(buf, "PNG")
                data = buf.getvalue()
        w_pt, h_pt = w_px * 72 / dpi, h_px * 72 / dpi
        page = doc.new_page(width=w_pt, height=h_pt)
        rect = fitz.Rect(0, 0, w_pt, h_pt)
        if data is None:
            page.insert_image(rect, filename=str(path))
        else:
            page.insert_image(rect, stream=data)
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}쪽")

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out), garbage=3, deflate=True)
    doc.close()
    return len(files)


def main():
    ap = argparse.ArgumentParser(description="낱장 이미지 폴더를 PDF 하나로 묶기")
    ap.add_argument("folder", type=Path, help="쪽 이미지가 들어 있는 폴더")
    ap.add_argument("-o", "--output", type=Path, required=True,
                    help='출력 PDF 경로 (EPUB 메타데이터용으로 "저자 - 제목.pdf" 권장)')
    ap.add_argument("--dpi", type=int, default=DEFAULT_DPI,
                    help=f"이미지에 DPI 정보가 없을 때 쓸 스캔 DPI (기본 {DEFAULT_DPI})")
    args = ap.parse_args()

    if not args.folder.is_dir():
        raise SystemExit(f"폴더가 아닙니다: {args.folder}")
    n = build_pdf(args.folder, args.output, args.dpi)
    print(f"완료: {n}쪽 → {args.output}")


if __name__ == "__main__":
    main()
