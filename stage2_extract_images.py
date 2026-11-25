"""
PDF-to-EPUB 파이프라인 - 2단계: 삽화 추출 및 마크다운 이미지 삽입
1단계에서 생성된 .md 파일의 IMAGE 플레이스홀더를 파싱하여
Surya로 삽화 영역을 감지하고, PyMuPDF로 크롭하여 이미지 저장,
마크다운에 이미지 경로를 삽입합니다.

사용법:
    python stage2_extract_images.py "책이름.pdf"
    python stage2_extract_images.py "책이름.pdf" --dpi 300
"""
import argparse
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from stage1_pdf_to_md import glue_sep  # noqa: E402

# Windows 콘솔(cp949)에서 이모지 출력 크래시 방지
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ── 설정 ──────────────────────────────────────────────
DEFAULT_DPI = 300  # 이미지 크롭용 (고해상도)
SURYA_DPI = 200    # Surya 레이아웃 감지용

# Surya에서 삽화로 간주할 레이블들
# 문장이 끝난 것으로 보는 마지막 글자 (닫는 따옴표·괄호 포함)
SENTENCE_END = re.compile(r"[.?!。…”’\"')\]」』]$")

IMAGE_LABELS = {"Figure", "Picture", "Image", "Table", "Chart", "Map"}


def parse_placeholders(md_text: str) -> list[dict]:
    """마크다운에서 IMAGE 플레이스홀더를 파싱"""
    # 빈 괄호가 없는 변형(![IMAGE:p5:설명])도 허용
    pattern = r"!\[IMAGE:p(\d+):([^\]]*)\](?:\(\))?(?!\()`?"  # 모델이 붙이는 꼬리 백틱도 함께
    matches = []
    for m in re.finditer(pattern, md_text):
        matches.append({
            "page_num": int(m.group(1)),
            "description": m.group(2),
            "full_match": m.group(0),
        })
    return matches


def detect_image_regions(pdf_path: str, page_nums: list[int]) -> dict[int, list[dict]]:
    """Surya로 지정된 페이지들의 삽화 영역을 감지
    Returns: {page_num: [{"bbox": [x0,y0,x1,y1], "label": str, "confidence": float}, ...]}
    """
    from surya.layout import LayoutPredictor

    doc = fitz.open(pdf_path)
    images = []
    page_map = []  # 이미지 인덱스 → 페이지 번호 매핑

    mat = fitz.Matrix(SURYA_DPI / 72, SURYA_DPI / 72)
    for pn in page_nums:
        page = doc[pn - 1]  # 0-based
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
        page_map.append(pn)

    doc.close()

    if not images:
        return {}

    print(f"  → Surya 레이아웃 감지 중 ({len(images)}페이지)...")
    try:  # Surya >= 0.17 needs a shared FoundationPredictor
        from surya.foundation import FoundationPredictor
        predictor = LayoutPredictor(FoundationPredictor())
    except ImportError:  # Surya 0.16
        predictor = LayoutPredictor()
    results = list(predictor(images))

    regions = {}
    for idx, result in enumerate(results):
        pn = page_map[idx]
        page_regions = []
        for box in result.bboxes:
            if box.label in IMAGE_LABELS:
                # polygon은 4꼭짓점 → bbox로 변환
                xs = [p[0] for p in box.polygon]
                ys = [p[1] for p in box.polygon]
                page_regions.append({
                    "bbox_surya": [min(xs), min(ys), max(xs), max(ys)],
                    "label": box.label,
                    "confidence": box.confidence,
                })
                print(f"    p{pn}: {box.label} (conf={box.confidence:.3f})")
        regions[pn] = page_regions

    return regions


def crop_image(pdf_path: str, page_num: int, surya_bbox: list[float],
               output_path: str, dpi: int) -> bool:
    """Surya bbox 좌표를 PDF 좌표로 변환하고 고해상도로 크롭"""
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]

    # Surya는 SURYA_DPI로 렌더링된 이미지 기준 좌표를 줌
    # PDF 포인트 좌표로 변환: pixel / (dpi/72) = points
    scale = SURYA_DPI / 72
    pdf_rect = fitz.Rect(
        surya_bbox[0] / scale,
        surya_bbox[1] / scale,
        surya_bbox[2] / scale,
        surya_bbox[3] / scale,
    )

    # 고해상도로 크롭
    crop_mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=crop_mat, clip=pdf_rect)
    pix.save(output_path)
    doc.close()

    print(f"    저장: {output_path} ({pix.width}x{pix.height})")
    return True


def main():
    parser = argparse.ArgumentParser(description="삽화 추출 및 마크다운 이미지 삽입")
    parser.add_argument("pdf_path", help="PDF 파일 경로")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="크롭 이미지 DPI (기본: 300)")
    parser.add_argument("--fallback", choices=["drop", "full"], default="drop",
                        help="삽화를 못 찾았을 때: drop=플레이스홀더 제거(기본), full=페이지 전체 크롭")
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    md_path = pdf_path.with_suffix(".md")

    if not pdf_path.exists():
        print(f"오류: PDF 파일을 찾을 수 없습니다: {pdf_path}")
        sys.exit(1)
    if not md_path.exists():
        print(f"오류: 마크다운 파일을 찾을 수 없습니다: {md_path}")
        print("  먼저 stage1_pdf_to_md.py를 실행하세요.")
        sys.exit(1)

    # 이미지 저장 폴더 생성
    img_dir = pdf_path.parent / f"{pdf_path.stem}_images"
    img_dir.mkdir(exist_ok=True)

    # 1. 플레이스홀더 파싱
    md_text = md_path.read_text(encoding="utf-8")
    placeholders = parse_placeholders(md_text)

    if not placeholders:
        print("플레이스홀더가 없습니다. 종료합니다.")
        sys.exit(0)

    print(f"플레이스홀더 {len(placeholders)}개 발견:")
    for ph in placeholders:
        print(f"  p{ph['page_num']}: {ph['description']}")
    print()

    # 2. Surya로 레이아웃 감지
    ph_by_page = {}  # page_num → [placeholder, ...] (마크다운 등장 순서 유지)
    for ph in placeholders:
        ph_by_page.setdefault(ph["page_num"], []).append(ph)

    page_nums = sorted(ph_by_page)
    regions = detect_image_regions(str(pdf_path), page_nums)

    # 감지가 부족한 페이지는 이웃 페이지(±1)도 감지
    # (stage1에서 모델이 페이지 번호를 한 페이지 잘못 셀 수 있음)
    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)
    doc.close()

    neighbor_pages = []
    for pn, phs in ph_by_page.items():
        if len(regions.get(pn, [])) < len(phs):
            for npn in (pn - 1, pn + 1):
                if (1 <= npn <= total_pages and npn not in regions
                        and npn not in ph_by_page and npn not in neighbor_pages):
                    neighbor_pages.append(npn)
    if neighbor_pages:
        print(f"  → 감지 부족, 이웃 페이지 추가 감지: {sorted(neighbor_pages)}")
        regions.update(detect_image_regions(str(pdf_path), sorted(neighbor_pages)))
    print()

    # 3. 이미지 크롭 및 저장
    # 같은 페이지에 플레이스홀더가 여러 개면, 감지된 영역을 위→아래 순서로 매칭
    print("이미지 크롭 중...")
    image_paths = {}  # full_match → 이미지 경로 (None이면 제거 대상)

    sorted_regions = {pn: sorted(rs, key=lambda r: r["bbox_surya"][1])
                      for pn, rs in regions.items()}
    consumed = {}  # page_num → 사용한 영역 수

    def take_region(pn: int):
        """페이지의 아직 안 쓴 감지 영역을 하나 소비"""
        rs = sorted_regions.get(pn, [])
        i = consumed.get(pn, 0)
        if i < len(rs):
            consumed[pn] = i + 1
            return rs[i], i
        return None, -1

    for pn, page_phs in ph_by_page.items():
        for ph in page_phs:
            region, idx = take_region(pn)
            src_pn = pn

            if region is None:
                # 이웃 페이지에서 빌려오기 (이웃이 플레이스홀더 페이지가 아닌 경우만)
                for npn in (pn - 1, pn + 1):
                    if npn in ph_by_page:
                        continue
                    region, idx = take_region(npn)
                    if region is not None:
                        src_pn = npn
                        print(f"  p{pn}: 자기 페이지에 삽화 없음 → 이웃 p{npn}의 "
                              f"{region['label']} 사용")
                        break

            if region is not None:
                suffix = f"_{idx+1}" if idx > 0 else ""
                img_filename = f"p{src_pn:03d}_{region['label'].lower()}{suffix}.png"
                img_path = img_dir / img_filename
                crop_image(str(pdf_path), src_pn, region["bbox_surya"], str(img_path), args.dpi)
                image_paths[ph["full_match"]] = f"{img_dir.name}/{img_filename}"
            elif args.fallback == "full":
                print(f"  p{pn}: 삽화 감지 실패 → 페이지 전체 크롭 (--fallback full)")
                img_filename = f"p{pn:03d}_full.png"
                img_path = img_dir / img_filename

                doc = fitz.open(str(pdf_path))
                page = doc[pn - 1]
                crop_mat = fitz.Matrix(args.dpi / 72, args.dpi / 72)
                pix = page.get_pixmap(matrix=crop_mat)
                pix.save(str(img_path))
                doc.close()
                print(f"    저장: {img_path} ({pix.width}x{pix.height})")
                image_paths[ph["full_match"]] = f"{img_dir.name}/{img_filename}"
            else:
                print(f"  ⚠️ p{pn}: 삽화 감지 실패 → 플레이스홀더 제거 "
                      f"(설명: {ph['description']})")
                image_paths[ph["full_match"]] = None

    print()

    # 4. 마크다운에 이미지 경로 삽입
    print("마크다운 업데이트 중...")
    updated_md = md_text
    removed = 0
    for full_match, img_rel_path in image_paths.items():
        if img_rel_path is None:
            # 플레이스홀더 제거 (허위 감지로 판단)
            # 문장 중간에 끼어든 가짜 플레이스홀더면 앞뒤 문단을 다시 붙인다
            def rejoin(m):
                if SENTENCE_END.search(m.group(1)):
                    return m.group(1) + "\n\n" + m.group(2)
                return m.group(1) + glue_sep(m.group(1), m.group(2)) + m.group(2)
            updated_md = re.sub(r"(\S+)[ \t]*\n\s*" + re.escape(full_match) + r"\s*\n\s*(\S+)",
                                rejoin, updated_md)
            updated_md = updated_md.replace(full_match, "")
            removed += 1
            continue
        # ![IMAGE:p5:설명]() → ![설명](이미지경로)
        desc = re.search(r"!\[IMAGE:p\d+:([^\]]*)\]", full_match).group(1)
        desc = desc.strip().strip("\"'“”‘’")  # 설명에 섞인 따옴표 제거
        replacement = f"![{desc}]({img_rel_path})"
        updated_md = updated_md.replace(full_match, replacement)
        print(f"  {full_match[:50]}... → {replacement[:50]}...")
    if removed:
        print(f"  제거된 플레이스홀더: {removed}개")

    # 저장
    updated_md_path = pdf_path.with_suffix(".md")
    updated_md_path.write_text(updated_md, encoding="utf-8")
    print(f"\n✅ 완료!")
    print(f"   마크다운: {updated_md_path}")
    print(f"   이미지 폴더: {img_dir}")
    print(f"   추출된 이미지: {sum(1 for v in image_paths.values() if v)}개")


if __name__ == "__main__":
    main()
