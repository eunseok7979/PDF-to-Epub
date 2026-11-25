"""PDF-to-EPUB 파이프라인 - 교차 검증용 2차 OCR
stage1(8081)과 다른 비전 모델로 페이지마다 본문을 따로 받아 둔다.
결과: <책이름>_ocr2/p0001.txt ... (페이지당 1파일, 재실행 시 이어서)

8080 서버(Qwen3.5-9B)는 컨텍스트가 8K라 한 요청에 한 페이지만 보낸다.
API 키는 --api-key 또는 환경변수 OCR2_API_KEY 로 넘긴다 (파일에 저장하지 않음).

사용법:
    python ocr_secondary.py "책이름.pdf" --api-key KEY
    python ocr_secondary.py "책이름.pdf" --pages 1-20 --workers 2
"""
import argparse
import base64
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitz  # PyMuPDF
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_API_BASE = "http://100.68.8.116:8080/v1"
DEFAULT_MODEL = "/opt/models/Qwen3.5-9B-Q8_0.gguf"
PROMPT = ("이 페이지의 본문 텍스트를 빠짐없이 그대로 옮겨 적으세요. 설명이나 요약 없이 텍스트만 출력하세요. "
          "페이지 번호와 머리글은 제외하세요. 글자가 없는 페이지면 아무것도 출력하지 마세요.")


def ocr_page(client: OpenAI, model: str, pdf_path: str, page_num: int, dpi: int) -> str:
    doc = fitz.open(pdf_path)
    b64 = base64.b64encode(doc[page_num - 1].get_pixmap(dpi=dpi).tobytes("jpeg")).decode()
    doc.close()
    resp = client.chat.completions.create(
        model=model, temperature=0, max_tokens=3000,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": PROMPT}]}],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return resp.choices[0].message.content or ""



def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (no-op elsewhere)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    ap = argparse.ArgumentParser(description="교차 검증용 2차 OCR")
    ap.add_argument("pdf_path")
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--api-key", default=os.environ.get("OCR2_API_KEY", "not-needed"))
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--pages", help="예: 1-20")
    ap.add_argument("--workers", type=int, default=2, help="동시 요청 수 (8080 서버 슬롯 2개)")
    args = ap.parse_args()
    keep_awake()

    pdf = Path(args.pdf_path)
    total = len(fitz.open(str(pdf)))
    first, last = 1, total
    if args.pages:
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", args.pages)
        first, last = int(m.group(1)), min(int(m.group(2) or m.group(1)), total)
    out_dir = pdf.parent / f"{pdf.stem}_ocr2"
    out_dir.mkdir(exist_ok=True)
    todo = [p for p in range(first, last + 1) if not (out_dir / f"p{p:04d}.txt").exists()]
    print(f"{pdf.name}: p{first}~p{last}, 남은 {len(todo)}쪽 → {out_dir}")
    client = OpenAI(base_url=args.api_base, api_key=args.api_key, timeout=600.0)
    t0 = time.time()

    def work(p):
        for attempt in range(3):
            try:
                text = ocr_page(client, args.model, str(pdf), p, args.dpi)
                (out_dir / f"p{p:04d}.txt").write_text(text, encoding="utf-8")
                return p, len(text)
            except Exception as e:
                print(f"  p{p} 오류 ({attempt + 1}/3): {e}", flush=True)
                time.sleep(20)
        return p, -1

    with ThreadPoolExecutor(args.workers) as ex:
        for i, (p, n) in enumerate(ex.map(work, todo), 1):
            if i % 20 == 0 or n < 0:
                print(f"  [{i}/{len(todo)}] p{p} {n}자, 경과 {time.time() - t0:.0f}초", flush=True)
    print(f"완료: {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
