"""
PDF-to-EPUB 파이프라인 - 1단계: PDF → Markdown
PDF를 청크로 분할하여 Qwen API로 마크다운 추출

- 각 페이지 이미지 앞에 [PAGE p{n}] 라벨을 넣어 실제 페이지 번호를 모델에 전달
  (멀티 청크에서 플레이스홀더 페이지 번호가 1부터 다시 시작하는 버그 방지)
- 응답이 max_tokens에 잘리면 청크를 반으로 나눠 자동 재시도
- 청크별 결과를 <책이름>_chunks/ 에 저장, 재실행 시 완료된 청크는 건너뜀 (resume)
- 각 페이지를 위→아래 가로 띠(strip)로 잘라 보냄. 서버가 이미지 1장을 약 340토큰으로
  줄이므로, 띠로 나누면 띠마다 토큰을 받아 실제 해상도가 올라감 (6띠: 92% → 99%)
- 모델의 thinking(추론)을 기본으로 끔: 속도 약 3배, 정확도도 상승

사용법:
    python stage1_pdf_to_md.py "책이름.pdf"
    python stage1_pdf_to_md.py "책이름.pdf" --api-base http://100.68.8.116:8080/v1 --api-key KEY --strips 1 --chunk-size 2
    python stage1_pdf_to_md.py "책이름.pdf" --strips 4 --chunk-size 12
    python stage1_pdf_to_md.py "책이름.pdf" --pages 1-8 --chunk-size 4   # 테스트용
    python stage1_pdf_to_md.py "책이름.pdf" --glue-api none   # 띄어쓰기 LLM 끄고 규칙만

청크를 이을 때 줄·쪽이 바뀌어 끊긴 자리의 띄어쓰기는 로컬 텍스트 LLM(GLUE_API_BASE)이
판단한다. 서버가 없거나 답이 이상하면 규칙(glue_sep)으로 판단한다.
"""
import argparse
import base64
import difflib
import io
import re
import sys
import time
from collections import deque
from pathlib import Path

import fitz  # PyMuPDF
from openai import OpenAI
from PIL import Image

# Windows 콘솔(cp949)에서 이모지 출력 크래시 방지
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── 설정 ──────────────────────────────────────────────
DEFAULT_API_BASE = "http://100.114.30.82:8081/v1"
DEFAULT_CHUNK_SIZE = 8     # 6띠 기준: 8쪽 x 6띠 x ~340토큰 ≈ 16K 입력
DEFAULT_DPI = 300          # 띠로 자르므로 원본은 고해상도로 렌더링
DEFAULT_STRIPS = 6
STRIP_OVERLAP = 0.03       # 띠 경계에서 줄이 잘리지 않도록 페이지 높이의 3%씩 겹침
DEFAULT_MAX_TOKENS = 16384

SYSTEM_PROMPT = """당신은 스캔된 단행본 PDF를 Markdown으로 변환하는 전문가입니다.

각 페이지 이미지 바로 앞에는 [PAGE p번호] 형식으로 그 페이지의 실제 페이지 번호가 표시되어 있습니다.
한 페이지가 여러 장의 가로 띠 이미지로 나뉘어 있으면, 그 띠들은 위에서 아래 순서이며 경계가 약간 겹칩니다.
겹친 줄은 한 번만 적고, 띠들을 이어 한 페이지로 변환하세요.

## 작업 규칙
1. 텍스트를 정확하게 추출하여 Markdown으로 변환하세요.
2. 제목은 #, 소제목은 ##, 소소제목은 ### 으로 표시하세요.
3. **삽화, 지도, 그림, 사진, 도표가 있는 위치에 반드시 다음 형식의 플레이스홀더를 삽입하세요:**
   `![IMAGE:p{페이지번호}:{설명}]()`
   - 페이지번호는 반드시 그 이미지 바로 앞에 표시된 [PAGE p번호]의 번호를 그대로 사용하세요.
   - 예시: [PAGE p57] 페이지에 지도가 있으면 → `![IMAGE:p57:중국 서부 지도]()`
4. 본문의 각주 번호는 인쇄된 번호 그대로 [^번호] 형식으로 표시하세요.
   - 각주 내용이 **그 페이지에 실제로 인쇄되어 있을 때만** 해당 위치 아래에 `[^번호]: 내용` 형식으로 적으세요. 각주 내용을 일반 문단으로 섞지 마세요.
   - 본문에 번호만 있고 그 페이지에 내용이 없으면(책 뒤에 모은 미주) [^번호]만 남기세요. 내용을 지어내거나 요약하거나 '생략', '내용 없음' 같은 문구를 적지 마세요.
   - 책 뒤에 모아 둔 주(미주) 목록 페이지는 `[^번호]:` 형식을 쓰지 말고, 인쇄된 대로 `1. 내용`처럼 번호와 마침표로 시작하는 줄로 적으세요.
5. 원본의 페이지 번호, 머리말, 꼬리말은 제외하세요.
6. 빈 페이지는 건너뛰세요.
7. [PAGE p번호] 라벨 자체는 출력에 포함하지 마세요. 플레이스홀더의 페이지번호에만 사용하세요.

## 중요
- 삽화를 절대 무시하지 마세요. 텍스트가 아닌 시각적 요소(지도, 그림, 사진, 도표, 삽화)가 보이면 반드시 플레이스홀더를 넣으세요.
- 삽화의 캡션이 있으면 플레이스홀더 아래에 *이탤릭*으로 표시하세요.
- 표지, 판권 페이지 등도 적절히 변환하세요.

아래 이미지들은 연속된 페이지입니다. Markdown으로 변환하세요."""


def split_strips(img: Image.Image, n: int) -> list[Image.Image]:
    """Split a page image into n horizontal strips with slight overlap."""
    if n <= 1:
        return [img]
    w, h = img.size
    step, ov = h / n, int(h * STRIP_OVERLAP)
    return [img.crop((0, max(0, int(i * step) - ov), w, min(h, int((i + 1) * step) + ov)))
            for i in range(n)]


def pdf_pages_to_base64(pdf_path: str, start: int, end: int, dpi: int,
                        strips: int = 1) -> list[dict]:
    """PDF 페이지 범위를 base64 JPEG 리스트로 변환. start/end는 1-based.
    각 항목의 "strips"는 그 페이지를 위→아래로 자른 띠 이미지들의 base64 리스트."""
    doc = fitz.open(pdf_path)
    total = len(doc)
    end = min(end, total)
    images = []
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    for i in range(start - 1, end):
        pix = doc[i].get_pixmap(matrix=mat)
        page_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        b64s = []
        for part in split_strips(page_img, strips):
            buf = io.BytesIO()
            part.save(buf, "JPEG", quality=92)
            b64s.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
        images.append({"page_num": i + 1, "strips": b64s})
    doc.close()
    return images


def call_qwen(client: OpenAI, images: list[dict], chunk_label: str,
              max_tokens: int, thinking: bool = False) -> tuple[str, bool]:
    """이미지 리스트를 Qwen API에 보내고 (마크다운, 잘림여부)를 반환.
    각 페이지의 띠 이미지들 앞에 실제 페이지 번호 라벨을 삽입한다."""
    content = [{"type": "text", "text": SYSTEM_PROMPT}]
    for img in images:
        content.append({"type": "text", "text": f"[PAGE p{img['page_num']}]"})
        for b64 in img["strips"]:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })

    print(f"  → API 호출 중 ({chunk_label})...", end="", flush=True)
    t0 = time.time()

    response = client.chat.completions.create(
        model="qwen3",
        messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens,
        temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
    )

    elapsed = time.time() - t0
    choice = response.choices[0]
    result = choice.message.content or ""
    truncated = choice.finish_reason == "length"
    status = " ⚠️ 잘림" if truncated else ""
    print(f" {elapsed:.1f}초, {len(result)}자{status}")
    return result, truncated


def strip_page_labels(md: str) -> str:
    """모델이 규칙을 어기고 출력에 남긴 [PAGE p..] 라벨 제거"""
    return re.sub(r"^\s*\[PAGE p\d+\]\s*$\n?", "", md, flags=re.MULTILINE)


def normalize_placeholders(md: str) -> str:
    """모델이 빈 괄호를 빼먹은 플레이스홀더(![IMAGE:p5:설명])에 ()를 붙여 정규화"""
    return re.sub(r"(!\[IMAGE:p\d+:[^\]]*\])(?!\()", r"\1()", md)


def validate_placeholders(md: str, start: int, end: int, chunk_label: str) -> None:
    """플레이스홀더 페이지 번호가 청크 범위를 벗어나면 경고"""
    nums = [int(n) for n in re.findall(r"!\[IMAGE:p(\d+):", md)]
    bad = [n for n in nums if not (start <= n <= end)]
    if bad:
        print(f"  ⚠️ 경고 ({chunk_label}): 범위 밖 플레이스홀더 페이지 번호 {bad} "
              f"(유효 범위 p{start}~p{end})")


SENTENCE_END = re.compile(r"[.?!。…”’\"')\]]\s*$|^\s*(#|!\[|\[\^)", re.M)
PAGE_MARK = "<!--page-->"  # a page break kept while joining; removed at the end


# 낱말 첫머리로는 잘 오지 않는 어미·조사 첫 글자. 끊긴 뒤쪽이 이걸로 시작하면 낱말 중간에서
# 끊긴 것으로 본다 (있었|다, 하였|으니). 텍스트 레이어는 줄 끝을 모두 줄바꿈으로만 적어서 판단에 못 쓴다.
_CONT_SOLO = set("다고며면서니지게는은을를에의도로와과요까네라던든")
_CONT_PAIR = {"으니", "으며", "으면", "으나", "니다", "었다", "였다", "았다", "는다", "였고", "었고", "에서", "으로", "에게", "까지", "부터"}


def glue_sep(left: str, right: str) -> str:
    """Separator for re-joining text cut mid-sentence: '' inside a word, ' ' between words."""
    lt, rt = left.rstrip(), right.lstrip()
    if not lt or not rt or not ("가" <= lt[-1] <= "힣") or not ("가" <= rt[0] <= "힣"):
        return " "
    head = re.match(r"[가-힣]+", rt).group()
    # 뒤 조각이 어미/조사 한 덩어리(다. / 으니 / 고)로 끝나면 앞말에 붙는 꼬리다
    if (len(head) == 1 and head in _CONT_SOLO) or head in _CONT_PAIR:
        return ""
    return " "


# Local text LLM that decides spacing where a line or page break cut the text.
# glue_sep only knows endings/particles, so a word split like '정치|론』' got a space.
GLUE_API_BASE = "http://100.122.5.105:8082/v1"
GLUE_CONTEXT = 25  # characters of context on each side of the break
_glue = {"base": GLUE_API_BASE, "client": None, "off": False, "llm": 0, "rule": 0}


def set_glue_api(base: "str | None") -> None:
    """Point the spacing LLM at another server; None or 'none' turns it off."""
    off = not base or base.lower() == "none"
    _glue.update(base=None if off else base, client=None, off=off)


def _glue_llm(left: str, right: str) -> "str | None":
    """Ask the LLM to rewrite the two pieces joined; read the space at the break.

    Returns '' or ' ', or None when the server is unavailable or the answer changed
    any character other than spaces (then the caller falls back to glue_sep).
    """
    if _glue["off"]:
        return None
    if _glue["client"] is None:
        _glue["client"] = OpenAI(base_url=_glue["base"], api_key="not-needed", timeout=60.0)
    prompt = ("스캔한 책을 옮겨 적다가 줄이 바뀐 자리에서 글이 두 조각으로 끊겼다. "
              "두 조각을 한국어 맞춤법에 맞는 띄어쓰기로 이어서 한 줄로 그대로 다시 써라. "
              "글자는 하나도 바꾸거나 더하지 말고, 설명 없이 이어 쓴 글만 답하라.\n"
              f"앞 조각: {left}\n뒤 조각: {right}")
    try:
        r = _glue["client"].chat.completions.create(
            model="local", messages=[{"role": "user", "content": prompt}],
            max_tokens=200, temperature=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        out = (r.choices[0].message.content or "").strip().strip('"')
    except Exception as e:
        print(f"\n  ⚠️ 띄어쓰기 판단 LLM 오류 ({_glue['base']}): {e}\n"
              f"     → 이후는 규칙(glue_sep)으로 판단합니다.")
        _glue["off"] = True
        return None
    if out.replace(" ", "") != (left + right).replace(" ", ""):
        return None
    n, k, seen = len(left.replace(" ", "")), 0, 0
    while seen < n:
        seen += out[k] != " "
        k += 1
    return " " if out[k:k + 1] == " " else ""


def decide_glue(left: str, right: str) -> str:
    """Separator for text cut at a line/page break.

    glue_sep's join (the rest is a lone ending/particle: '것이|다.') is reliable and
    kept; only where it would put a space does the LLM decide ('정치|론』').
    """
    lt, rt = left.rstrip(), right.lstrip()
    rule = glue_sep(left, right)
    if rule == " " and lt and rt and "가" <= lt[-1] <= "힣" and "가" <= rt[0] <= "힣":
        sep = _glue_llm(lt.rsplit("\n", 1)[-1][-GLUE_CONTEXT:].lstrip(),
                        rt.split("\n", 1)[0][:GLUE_CONTEXT].rstrip())
        if sep is not None:
            _glue["llm"] += 1
            if _glue["llm"] % 20 == 0:
                print(f"  … 띄어쓰기 판단 {_glue['llm']}곳", flush=True)
            return sep
    _glue["rule"] += 1
    return rule


def tidy_md(md: str) -> str:
    """Fix two recurring OCR layout artefacts.

    - a running page number read as a heading ('# 35') in the middle of a paragraph:
      drop it and re-join the two halves of the paragraph
    - a verb ending split off at a line break ('깨뜨렸 다.', '것이옵니 다.')
    """
    def rejoin(m):
        left, right = m.group(1), m.group(2)
        s = m.string
        left_line = s[s.rfind("\n", 0, m.start(1)) + 1:m.end(1)]
        right_line = s[m.start(2):(s.find("\n", m.start(2)) + 1 or len(s) + 1) - 1]
        # judge by the whole lines: a footnote or heading line never runs on into the text
        if (SENTENCE_END.search(left_line) or left_line.lstrip().startswith("<!--")
                or re.match(r"\s*(#|!\[|\[\^|>|<!--|\d{1,4}\.\s)", right_line)):
            return left + f"\n\n{PAGE_MARK}\n\n" + right
        return left + decide_glue(s[max(0, m.start(1) - 30):m.end(1)],
                                  s[m.start(2):m.end(2) + 30]) + right
    # a page number written as a footnote ('[^1]: 75'): drop the nearest preceding
    # reference '[^1]' too, then treat the definition line like a page-number heading
    for m in reversed(list(re.finditer(r"^\[\^(\w+)\]:\s*\d{1,4}\s*$", md, flags=re.M))):
        ref = md.rfind(f"[^{m.group(1)}]", 0, m.start())
        md = md[:m.start()] + "# 0" + md[m.end():]
        if ref >= 0 and md[ref + len(m.group(1)) + 3:ref + len(m.group(1)) + 4] != ":":
            md = md[:ref] + md[ref + len(m.group(1)) + 3:]
    # a running head with its folio read as a heading ('# 16 | 책 제목', '# 장 제목 | 31'):
    # remember the head text, then treat the line like a page-number heading
    heads = set()

    def folio(m):
        heads.add(m.group(1) or m.group(2))
        return "# 0"
    md = re.sub(r"^#{1,6}[ \t]*(?:\d{1,4}[ \t]*\|[ \t]*([^|\n]*?)|([^|\n]*?)[ \t]*\|[ \t]*\d{1,4})[ \t]*$",
                folio, md, flags=re.M)
    heads = {h.strip() for h in heads if h.strip()}
    lines = md.split("\n")
    prev, seen = "", set()  # last non-blank line before the current one
    for i, line in enumerate(lines):
        m = re.match(r"#{1,6}[ \t]+(.+?)[ \t]*$", line)
        if m:
            text = m.group(1)
            # the same running head without a folio: inside a paragraph, or again after
            # its first use (the title page has the book title as a heading too)
            if text in heads and prev and not prev.startswith("#") and (
                    text in seen or not SENTENCE_END.search(prev.rstrip())):
                lines[i] = "# 0"
            # a paragraph (e.g. a numbered one: '1 스피노자 철학의 …다.') read as a heading
            elif len(text) > 60 and re.search(r"[.?!][\"'”’)]?$|다[.?!]", text):
                lines[i] = text
            seen.add(text)
        # a page-number line ('# 0', also the chunk-boundary mark) is not the line before
        if line.strip() and not re.fullmatch(r"#{1,6}[ \t]*\d{1,4}[ \t]*", lines[i].strip()):
            prev = lines[i]
    md = "\n".join(lines)
    # a horizontal rule at a page break inside the text (kept before a real heading; the
    # model draws the rule above a page's footnotes, often right before the running head)
    md = re.sub(r"^---\s*$(?=\s*\n\s*(?:[^#\s]|#{1,6}[ \t]*\d{1,4}[ \t]*$))", "# 0", md, flags=re.M)
    # back-to-back page-number lines (rule + running head) count as one page break
    md = re.sub(r"^#{1,6}[ \t]*\d{1,4}[ \t]*\n(?:[ \t]*\n)*(?=#{1,6}[ \t]*\d{1,4}[ \t]*$)", "",
                md, flags=re.M)
    md = re.sub(r"(\S+)[ \t]*\n\s*#{1,6}\s*\d{1,4}\s*\n\s*(\S+)", rejoin, md)
    # leftovers at chunk edges: keep the page break as a mark for join_split_paragraphs
    md = re.sub(r"^#{1,6}\s*\d{1,4}\s*$\n?", PAGE_MARK + "\n", md, flags=re.M)
    # 받침 ㅆ인 글자나 '니' 뒤에 떨어진 '다' (했 다 / 였 다 / 옵니 다)
    md = re.sub(r"([가-힣])\s+(다[.?!,”’\"']|다$)",
                lambda m: m.group(1) + m.group(2)
                if (ord(m.group(1)) - 0xAC00) % 28 == 20 or m.group(1) == "니" else m.group(0),
                md, flags=re.M)
    return md


FN_REF = re.compile(r"\[\^([^\]\s]+)\](?!:)")
FN_DEF = re.compile(r"^\[\^([^\]\s]+)\]:", re.M)


# a note the vision model made up instead of reading it: '원문 각주 3번 내용 (생략됨)',
# '[본문 내용 없음]', '(본문에는 각주 번호가 보이나 … 확인 불가)'
_PLACEHOLDER_NOTE = re.compile(
    r"^\[\^[^\]\s]+\]:[ \t]*(?=.{0,100}$)(?=.*(?:각주|주석|본문))"
    r"(?=.*(?:생략|누락|내용\s*없음|확인\s*불가|해당합니다|포함되어\s*있지\s*않|보이나|잘려|원문\s*각주)).*\n?",
    re.M)


def drop_placeholder_notes(md: str) -> str:
    """Remove note lines that only say the note text is missing (the reference stays)."""
    return _PLACEHOLDER_NOTE.sub("", md)


def renumber_footnotes(parts: list[str]) -> list[str]:
    """Give footnotes book-wide unique numbers.

    Each chunk numbers its footnotes from [^1] again, so joined chunks would collide.
    A reference whose note fell into the next chunk (the page broke between them) is
    paired with that chunk's unreferenced note of the same label.

    A reference that never gets a note (an endnote: its text is at the back of the
    book) keeps its printed number as [^~N], and so does a note without a reference
    ([^~N]: ...), so stage2b can pair endnotes with their chapter's references.
    """
    n = 0
    carry = []  # (global id, label) of the previous chunk's references still waiting
    orig, resolved, dropped = {}, set(), set()
    out = []
    tok = re.compile(r"^\[\^([^\]\s]+)\]:[ \t]*(.*)$|\[\^([^\]\s]+)\](?!:)", re.M)
    for md in parts:
        local, pending = {}, []  # label -> id of the latest reference; ids awaiting a note

        def sub(m):
            nonlocal n
            if m.group(3) is not None:  # a reference
                n += 1
                local[m.group(3)] = n
                orig[n] = m.group(3)
                pending.append(n)
                return f"[^{n}]"
            lab, body = m.group(1), m.group(2)
            g = local.get(lab)
            if re.fullmatch(r"\d{1,4}", body.strip()):
                if g in pending:        # its reference was the page number too
                    pending.remove(g)
                    dropped.add(g)
                return f"[^pg{n}]: {body}"   # a page number posing as a note: tidy_md drops it
            if g in pending:            # note for a reference earlier in this chunk
                pending.remove(g)
            else:
                c = next((c for c in carry if c[1] == lab), None)
                if c is None:           # note without any reference
                    return f"[^~{lab}]: {body}"
                carry.remove(c)         # note whose reference was in the previous chunk
                g = c[0]
            resolved.add(g)
            return f"[^{g}]: {body}"
        out.append(tok.sub(sub, md))
        carry = [(g, orig[g]) for g in pending]

    def fix_ref(m):
        g = int(m.group(1))
        return "" if g in dropped else m.group(0) if g in resolved else f"[^~{orig[g]}]"
    return [re.sub(r"\[\^(\d+)\](?!:)", fix_ref, md) for md in out]


def merge_continued_notes(md: str) -> str:
    """Re-attach a footnote that runs on to the next page.

    On the next page the rest of the note starts without a number, so the model writes
    it as a new, unreferenced note (and sometimes also as a body paragraph). An
    unreferenced note right after a note that ends mid-sentence is that note's rest:
    append it there, and drop a body paragraph that repeats it.
    """
    refs = set(FN_REF.findall(md))
    lines = md.split("\n")
    drop, prev = set(), None  # prev: index of the last footnote line seen
    for i, line in enumerate(lines):
        m = re.match(r"\[\^([^\]\s]+)\]:[ \t]*(.*)$", line)
        if not m:
            continue
        label, body = m.group(1), m.group(2).strip()
        p_label = lines[prev][2:].split("]:", 1)[0] if prev is not None else ""
        p_body = lines[prev].split("]:", 1)[1].strip() if prev is not None else ""
        # [^~63]: then [^~64]: is the next note of a list (endnotes), not a continuation
        nxt = re.fullmatch(r"~(\d+)", label) and p_label == f"~{int(label[1:]) - 1}"
        if label in refs or nxt or not body or not p_body or SENTENCE_END.search(p_body):
            prev = i
            continue
        lines[prev] = lines[prev].rstrip() + decide_glue(p_body, body) + body
        drop.add(i)
        bare = body.replace(" ", "")
        if len(bare) >= 20:  # the same text also written as a body paragraph nearby
            after = [k for k in range(i + 1, len(lines)) if lines[k].strip()][:3]
            for k in [*range(prev + 1, i), *after]:
                t = lines[k].strip()
                if t and not re.match(r"(#|!\[|\[\^|>)", t) and difflib.SequenceMatcher(
                        None, t.replace(" ", ""), bare, autojunk=False).ratio() >= 0.9:
                    drop.add(k)
    if not drop:
        return md
    md = "\n".join(line for k, line in enumerate(lines) if k not in drop)
    return re.sub(r"\n{3,}", "\n\n", md)


def join_split_paragraphs(md: str) -> str:
    """Join a sentence that a page's footnotes cut into two paragraphs.

    The notes sit at the bottom of the page, between the end of one page's text and the
    start of the next. A paragraph that stops mid-sentence, followed only by notes and
    then plain text, continues in that text; the notes move after the joined paragraph.
    Plain text right after the notes with no page break in between is still on that page,
    below its notes: if the last note stops mid-sentence, that text is the note running on
    (written without a marker), so it joins the note. Text after a page break is the next
    page's top, i.e. body text.
    """
    def is_body(b):
        return bool(b.strip()) and not re.match(
            r"\s*(#|!\[|\[\^|>|\||[-*+]\s|\d+\.\s|<!--|---)", b)

    blocks = re.split(r"\n[ \t]*\n", md)
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if is_body(b) and not SENTENCE_END.search(b.rstrip().rsplit("\n", 1)[-1]):
            j, notes, page_break = i + 1, [], False
            while j < len(blocks) and (blocks[j].lstrip().startswith("[^")
                                       or blocks[j].strip() == PAGE_MARK):
                if blocks[j].strip() == PAGE_MARK:
                    page_break = bool(notes)  # a break after the notes
                else:
                    notes.append(j)
                    page_break = False
                j += 1
            if notes and j < len(blocks) and is_body(blocks[j]):
                k = notes[-1]
                note = blocks[k].rstrip()
                tail = re.sub(r"^\[\^[^\]\s]+\]:\s*", "", note.rsplit("\n", 1)[-1])
                if (not page_break and "가" <= note[-1] <= "힣"
                        and not SENTENCE_END.search(tail)):
                    blocks[k] = note + decide_glue(note, blocks[j]) + blocks[j].lstrip()
                    del blocks[j]
                    continue
                joined = b.rstrip() + decide_glue(b, blocks[j]) + blocks[j].lstrip()
                blocks[i:j + 1] = [joined] + [blocks[n] for n in notes]
                continue  # the joined paragraph may run on over the next page too
        i += 1
    return "\n\n".join(blocks)


# Particles that never stand alone as a word. The vision model reads a print line break
# before one as a space ('신문 을'); 이/가/도/다 can be words ('이 기간', '다 함께').
_LONE_PARTICLE = re.compile(r"(?<=[가-힣]) (을|를|은|는|의|에|과|로)(?=[\s.,!?;:)\]”’\"'…]|$)", re.M)


def attach_lone_particles(md: str) -> str:
    """Attach a particle left standing alone after a word ('신문 을' → '신문을').

    '은' is also a noun (silver: '정명수에게 은 일천 냥'); as a particle it follows only
    a syllable with a final consonant, so it is attached only there.
    """
    def sub(m):
        if m.group(1) == "은" and (ord(md[m.start() - 1]) - 0xAC00) % 28 == 0:
            return m.group(0)
        return m.group(1)
    return _LONE_PARTICLE.sub(sub, md)


def join_chunks(parts: list[str]) -> str:
    """Join chunk outputs; glue a paragraph that was cut at a chunk boundary.

    If a chunk ends mid-sentence (no closing punctuation) and the next chunk
    starts with plain text, the two pieces belong to the same paragraph.
    """
    out = ""
    _glue.update(llm=0, rule=0)
    for md in renumber_footnotes([drop_placeholder_notes(p) for p in parts]):
        md = md.strip()
        if not md:
            continue
        if not out:
            out = md
            continue
        last_line = out.rsplit("\n", 1)[-1]
        first_line = md.split("\n", 1)[0]
        if (last_line.strip() and not SENTENCE_END.search(last_line)
                and first_line.strip() and not re.match(r"\s*(#|!\[|\[\^|[-—―]\s|\d{1,4}\.\s)", first_line)):
            out = out.rstrip(" ") + decide_glue(out, md) + md
        else:
            # mark the page break; before a heading line (often the running head) use a
            # page-number line, so tidy_md joins across it exactly as within a chunk
            out += ("\n\n# 0\n\n" if first_line.lstrip().startswith("#")
                    else f"\n\n{PAGE_MARK}\n\n") + md
    # continued notes first: their duplicate body paragraph must not be joined as text
    out = join_split_paragraphs(merge_continued_notes(tidy_md(out)))
    out = re.sub(rf"\n*[ \t]*{PAGE_MARK}[ \t]*\n*", "\n\n", out).strip() + "\n"
    out = re.sub(r"\n{3,}", "\n\n", attach_lone_particles(out))
    if _glue["llm"] or _glue["rule"]:
        print(f"   끊긴 자리 띄어쓰기: LLM {_glue['llm']}곳, 규칙 {_glue['rule']}곳")
    return out


def parse_pages_arg(pages: str, total: int) -> tuple[int, int]:
    """'5' 또는 '1-8' 형식을 (start, end)로 변환"""
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", pages.strip())
    if not m:
        print(f"오류: --pages 형식이 잘못됨: {pages} (예: 5 또는 1-8)")
        sys.exit(1)
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else start
    return max(1, start), min(end, total)



def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (no-op elsewhere)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    parser = argparse.ArgumentParser(description="PDF → Markdown (Qwen API)")
    parser.add_argument("pdf_path", help="PDF 파일 경로")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help="Qwen API base URL")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="청크당 페이지 수")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="이미지 DPI")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="응답 최대 토큰")
    parser.add_argument("--pages", help="처리할 페이지 범위 (예: 1-8), 생략 시 전체")
    parser.add_argument("--fresh", action="store_true", help="저장된 청크 결과 무시하고 처음부터")
    parser.add_argument("--strips", type=int, default=DEFAULT_STRIPS,
                        help=f"페이지당 가로 띠 수 (기본: {DEFAULT_STRIPS}, 1이면 자르지 않음)")
    parser.add_argument("--thinking", action="store_true", help="모델 thinking(추론) 켜기 (기본: 끔)")
    parser.add_argument("--api-key", default="not-needed", help="API 키 (필요한 서버만)")
    parser.add_argument("--glue-api", default=GLUE_API_BASE,
                        help="끊긴 자리 띄어쓰기를 판단할 텍스트 LLM 주소 ('none'이면 규칙만)")
    args = parser.parse_args()
    set_glue_api(args.glue_api)
    keep_awake()

    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        print(f"오류: 파일을 찾을 수 없습니다: {pdf_path}")
        sys.exit(1)

    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)
    doc.close()

    first, last = (parse_pages_arg(args.pages, total_pages) if args.pages
                   else (1, total_pages))

    print(f"PDF: {pdf_path.name}")
    print(f"총 {total_pages}페이지 중 p{first}~p{last} 처리, {args.chunk_size}페이지씩 청크 분할")
    print(f"DPI: {args.dpi}, 띠: {args.strips}, thinking: {'켬' if args.thinking else '끔'}, "
          f"max_tokens: {args.max_tokens}, API: {args.api_base}")
    print()

    # 청크별 중간 결과 저장 폴더 (resume용)
    chunks_dir = pdf_path.parent / f"{pdf_path.stem}_chunks"
    chunks_dir.mkdir(exist_ok=True)

    # 초기 청크 분할
    queue = deque()
    for start in range(first, last + 1, args.chunk_size):
        end = min(start + args.chunk_size - 1, last)
        queue.append((start, end))

    print(f"초기 청크 {len(queue)}개: {list(queue)}")
    print()

    client = OpenAI(base_url=args.api_base, api_key=args.api_key, timeout=1800.0)

    # API 연결 확인 (서버가 죽어 있으면 청크 분할 재시도가 무의미하므로 먼저 중단)
    try:
        client.models.list()
    except Exception as e:
        print(f"오류: API 서버에 연결할 수 없습니다 ({args.api_base}): {e}")
        sys.exit(1)

    results = []  # (start, end, markdown)
    done_count = 0

    while queue:
        start, end = queue.popleft()
        chunk_label = f"p{start}-{end}"
        chunk_file = chunks_dir / f"p{start:04d}-p{end:04d}.md"

        if chunk_file.exists() and not args.fresh:
            print(f"[skip] {chunk_label}: 저장된 결과 사용 ({chunk_file.name})")
            results.append((start, end, chunk_file.read_text(encoding="utf-8")))
            continue

        done_count += 1
        print(f"[{done_count}] 페이지 {start}~{end} 처리 중... (남은 청크 {len(queue)}개)")

        print(f"  → 이미지 변환 중...", end="", flush=True)
        images = pdf_pages_to_base64(str(pdf_path), start, end, args.dpi, args.strips)
        print(f" {len(images)}페이지")

        try:
            md, truncated = call_qwen(client, images, chunk_label, args.max_tokens, args.thinking)
        except Exception as e:
            if end > start:
                mid = (start + end) // 2
                print(f"  ❌ API 오류: {e}")
                print(f"  → 청크 분할 재시도: p{start}-{mid} / p{mid+1}-{end}")
                queue.appendleft((mid + 1, end))
                queue.appendleft((start, mid))
                continue
            # 단일 페이지: 일시적 서버 장애일 수 있으므로 60초 간격으로 2회 재시도
            print(f"  ❌ API 오류 (단일 페이지): {e}")
            md = None
            for attempt in (1, 2):
                print(f"  → 60초 후 재시도 {attempt}/2...")
                time.sleep(60)
                try:
                    md, truncated = call_qwen(client, images, chunk_label, args.max_tokens, args.thinking)
                    break
                except Exception as e2:
                    print(f"  ❌ 재시도 실패: {e2}")
            if md is None:
                md = f"\n\n<!-- ERROR: page p{start} failed: {e} -->\n\n"
                results.append((start, end, md))
                print()
                continue

        if truncated and end > start:
            mid = (start + end) // 2
            print(f"  → 응답이 잘려서 청크 분할 재시도: p{start}-{mid} / p{mid+1}-{end}")
            queue.appendleft((mid + 1, end))
            queue.appendleft((start, mid))
            continue
        if truncated:
            print(f"  ⚠️ 단일 페이지인데도 응답이 잘림 (p{start}). 결과를 그대로 사용합니다.")

        md = strip_page_labels(md)
        validate_placeholders(md, start, end, chunk_label)
        chunk_file.write_text(md, encoding="utf-8")
        results.append((start, end, md))
        print()

    # 페이지 순서대로 합치기 (저장된 청크 포함 전체 정규화)
    results.sort(key=lambda r: r[0])
    final_md = join_chunks([normalize_placeholders(md) for _, _, md in results])

    output_path = pdf_path.with_suffix(".md")
    output_path.write_text(final_md, encoding="utf-8")
    print(f"✅ 완료: {output_path}")
    print(f"   총 {len(final_md):,}자, 청크 {len(results)}개")

    placeholders = re.findall(r"!\[IMAGE:p(\d+):([^\]]*)\]\(\)", final_md)
    print(f"   삽화 플레이스홀더: {len(placeholders)}개")
    for p, desc in placeholders:
        print(f"     - p{p}: {desc}")


if __name__ == "__main__":
    main()
