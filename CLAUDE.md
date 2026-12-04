# CLAUDE.md — PDF-to-EPUB Converter

## 작업 규칙

### 대화 스타일
- 새로운 지시를 받으면 **코드를 짜기 전에**:
  1. 내가 뭘 원하는지 자기 말로 요약해서 확인할 것
  2. 불확실한 점이 있으면 질문할 것
  3. 접근 방식을 제안하고 승인받은 후에 코딩 시작
- 사용자가 "그냥 해" 또는 "바로 짜줘"라고 명시적으로 말한 경우에만 확인 없이 코딩할 것

### 변경 범위
- 변경 전에 영향받는 파일 목록을 먼저 보여줄 것
- 기존 코드를 삭제하거나 대체할 때는 반드시 이유를 설명할 것

### 언어
- 한국어로 대화할 것 (존댓말)
- 코드 주석은 영어로 작성할 것
- 커밋 메시지는 영어로 작성할 것

### 저장소
- 책 PDF·EPUB·변환 결과(`*_chunks/`, `*_images/`, `runs/`, `output/`)는 커밋하지 않는다 (저작권, 용량).

---

## 프로젝트 개요

스캔된 PDF(한국어/영어)를 reflowable EPUB으로 변환하는 도구.
비전 LLM으로 페이지를 Markdown으로 받아 내고, 단계별로 다듬어 EPUB3로 만든다.

### 파이프라인 (`stage*.py`)

| 단계 | 파일 | 하는 일 |
|---|---|---|
| 0 | `images_to_pdf.py` | (입력이 낱장 이미지 폴더일 때만) 이미지를 숫자 순서로 PDF 하나로 묶음. 텍스트 레이어가 없어 stage1b가 거의 모두 사람에게 물음 |
| 1 | `stage1_pdf_to_md.py` | PDF를 청크·가로 띠로 잘라 비전 LLM(8081)에 보내 Markdown 추출. 청크 결과는 `<책>_chunks/`에 저장, 재실행 시 이어서 함. 내용 없는 미주 번호는 `[^~N]`으로 남김 |
| 1.5 | `stage1b_crosscheck.py` + `ocr_secondary.py` + `review_gui.py` | 2차 OCR(8080)과 대조, PDF 텍스트 레이어로 판정, 남은 차이만 GUI로 사람에게 물음. `--apply`로 반영 (원본은 `<책>.stage1.md`로 보존) |
| 2 | `stage2_extract_images.py` | Surya로 삽화 영역 감지, PyMuPDF로 잘라 이미지 링크 삽입 |
| 2.5 | `stage2b_structure.py` | 본문 범위·목차(인쇄된 차례 기준)·표제지 정리, 책 뒤 미주를 장별로 본문 번호와 짝지어 장 끝 각주로 옮김. 답은 `<책>_book.json`에 저장 |
| 3 | `stage3_md_to_epub.py` | h1 기준 챕터 분할, TOC, 메타데이터("저자 - 제목.md"), 표지(PDF 1쪽) → EPUB3 |

### LLM 서버 (Tailscale)
- `100.114.30.82:8081` — stage1 비전 모델 (Qwen)
- `100.68.8.116:8080` — 2차 OCR 비전 모델 (Qwen3.5-9B, 컨텍스트 8K, 슬롯 2개)
- `100.122.5.105:8082` — 텍스트 모델 (DeepSeek), OpenAI·Anthropic 호환. 대량 작업용 (전역 CLAUDE.md 참고)

### 옛 코드
`main.py`, `pdf_extractor.py`, `structure_parser.py`, `layout_analyzer.py`, `epub_builder.py`,
`notes_linker.py`, `ocr/` 는 이전 삼중 OCR(PaddleX + PyMuPDF/Tesseract/EasyOCR 투표) 구조다.
현재 `stage*` 파이프라인은 이것들을 쓰지 않는다.
