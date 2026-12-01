"""OCR 차이 검토기: 자동 판정이 안 된 곳만 사람에게 묻는다.

입력 JSON은 차이 목록이다. 각 항목:
  a, b            두 OCR 후보 (a=8080, b=8081)
  left, right     앞뒤 문맥
  crop            해당 줄 이미지(PNG) 경로
  tl              PDF 텍스트 레이어(스캔 시 OCR)가 고른 쪽 ("8080" | "8081" | "?")
  v8081, v8080    비전 재확인 판정 ("8080" | "8081" | "?")
  deepseek        텍스트 판정 ("8080" | "8081" | "?")

자동 채택 규칙:
  - tl 필드가 있으면(텍스트 레이어가 있는 책): 텍스트 레이어가 고른 쪽을 채택.
    텍스트 레이어가 판단하지 못한 곳("?")만 묻는다.
    (남한산성 3쪽 시험: 22곳 중 19곳 자동, 오류 1, 질문 3)
  - tl 필드가 없으면: 비전 둘이 같은 답이고 DeepSeek이 반대하지 않으면 채택.
나머지는 화면에 띄워 묻는다. 같은 후보 쌍(예: 김상현은/김상헌은)은
한 번 답하면 나머지에도 자동 적용된다.

키: 1 / 2 OCR 후보, 3 텍스트 레이어 읽기(있을 때), 4 또는 E 직접 입력, S 건너뛰기, ← 이전, Esc 종료.
결과는 --out JSON에 매 판정마다 저장되며, 다시 실행하면 이어서 한다.

사용법:
    python review_gui.py diffs.json --out decisions.json
"""
import argparse
import json
import re
import tkinter as tk
from pathlib import Path
from tkinter import simpledialog

flat = lambda s: re.sub(r"\s+", " ", s or "").strip()


def route(item: dict) -> str | None:
    """Return auto-picked side ('8080'/'8081') or None if a human must decide."""
    if "tl" in item:  # text layer present: it is the most reliable tie-breaker
        return item["tl"] if item["tl"] in ("8080", "8081") else None
    v1, v2, ds = item.get("v8081", "?"), item.get("v8080", "?"), item.get("deepseek", "?")
    if v1 == v2 != "?" and ds in ("?", v1):
        return v1
    return None


def pair_key(item: dict) -> tuple[str, str]:
    return flat(item["a"]), flat(item["b"])


class Review(tk.Tk):
    def __init__(self, items: list[dict], out: Path, base: Path):
        super().__init__()
        self.items, self.out, self.base = items, out, base
        self.queue = [i for i, x in enumerate(items) if x.get("source") is None]
        self.pos = 0
        self.title("OCR 차이 검토")
        self.geometry("1500x520")
        f = ("맑은 고딕", 16)
        self.info = tk.Label(self, font=("맑은 고딕", 11), anchor="w")
        self.info.pack(fill="x", padx=12, pady=(10, 0))
        self.img_label = tk.Label(self, bg="white")
        self.img_label.pack(pady=10)
        self.ctx = tk.Label(self, font=f, wraplength=1400)
        self.ctx.pack(pady=6)
        row = tk.Frame(self)
        row.pack(pady=10)
        self.btn1 = tk.Button(row, font=f, width=24, command=lambda: self.choose("a"))
        self.btn2 = tk.Button(row, font=f, width=24, command=lambda: self.choose("b"))
        self.btn3 = tk.Button(row, font=f, width=24, command=lambda: self.choose("tlt"))
        self.btn4 = tk.Button(row, font=f, text="4: 직접 입력", command=self.custom)
        for b in (self.btn1, self.btn2, self.btn3, self.btn4):
            b.pack(side="left", padx=8)
        self.bind("1", lambda e: self.choose("a"))
        self.bind("2", lambda e: self.choose("b"))
        self.bind("3", lambda e: self.choose("tlt"))
        self.bind("4", lambda e: self.custom())
        self.bind("e", lambda e: self.custom())
        self.bind("s", lambda e: self.step(1))
        self.bind("<Left>", lambda e: self.step(-1))
        self.bind("<Escape>", lambda e: self.destroy())
        self.show()

    def show(self):
        if not self.queue:
            self.info.config(text="물어볼 곳이 없습니다.")
            return
        self.pos = max(0, min(self.pos, len(self.queue) - 1))
        x = self.items[self.queue[self.pos]]
        left = sum(1 for i in self.queue if self.items[i].get("source") is None)
        done = f" — 현재 선택: {x['final']}" if x.get("final") is not None else ""
        whole = "  — 줄 위치를 찾지 못해 쪽 전체를 보여 줍니다" if x.get("whole_page") else ""
        self.info.config(text=f"{self.pos + 1}/{len(self.queue)}  (남은 {left})  p{x.get('page', '?')}{done}{whole}")
        if x.get("crop"):
            crop = Path(x["crop"]) if Path(x["crop"]).is_absolute() else self.base / x["crop"]
            self.photo = tk.PhotoImage(file=str(crop))
            if self.photo.width() > 1450:
                self.photo = self.photo.subsample(2)
            self.img_label.config(image=self.photo, text="")
        else:  # line could not be located: point the reviewer at the page instead
            self.photo = None
            self.img_label.config(image="", text=f"줄 이미지 없음 — PDF {x.get('pages', [x.get('page')])}쪽에서 확인",
                                  font=("맑은 고딕", 14))
        self.ctx.config(text=f"…{flat(x['left'])[-25:]}  [ ? ]  {flat(x['right'])[:25]}…")
        self.btn1.config(text=f"1: {flat(x['a'])}")
        self.btn2.config(text=f"2: {flat(x['b'])}")
        if x.get("tlt"):  # the PDF text layer read it differently from both OCRs
            self.btn3.config(text=f"3: {flat(x['tlt'])} (텍스트 레이어)", state="normal")
        else:
            self.btn3.config(text="3: (텍스트 레이어 없음)", state="disabled")

    def decide(self, text: str, side: str):
        x = self.items[self.queue[self.pos]]
        x.update(final=text, pick=side, source="human")
        # propagate to other undecided items with the same candidate pair
        for i in self.queue:
            y = self.items[i]
            if y is not x and y.get("source") is None and pair_key(y) == pair_key(x):
                y.update(final=text, pick=side, source="propagated")
        self.save()
        nxt = [p for p in range(len(self.queue)) if self.items[self.queue[p]].get("source") is None]
        if nxt:
            self.pos = next((p for p in nxt if p > self.pos), nxt[0])
            self.show()
        else:
            self.info.config(text=f"완료: {self.out}")
            self.after(800, self.destroy)

    def choose(self, side: str):
        if self.queue:
            x = self.items[self.queue[self.pos]]
            if side == "tlt" and not x.get("tlt"):
                return
            self.decide(x[side], {"a": "8080", "b": "8081", "tlt": "textlayer"}[side])

    def custom(self):
        if not self.queue:
            return
        x = self.items[self.queue[self.pos]]
        text = simpledialog.askstring("직접 입력", "이미지에 보이는 글자:", initialvalue=flat(x.get("tlt") or x["a"]), parent=self)
        if text and any(c.isalnum() for c in text):  # '?' or blank = unsure: leave undecided
            self.decide(text, "custom")
        elif text is not None:
            self.step(1)

    def step(self, d: int):
        self.pos += d
        self.show()

    def save(self):
        self.out.write_text(json.dumps(self.items, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="OCR 차이 검토기")
    ap.add_argument("diffs", type=Path, help="차이 목록 JSON")
    ap.add_argument("--out", type=Path, required=True, help="판정 결과 JSON (있으면 이어서)")
    args = ap.parse_args()
    src = args.out if args.out.exists() else args.diffs
    items = json.loads(src.read_text(encoding="utf-8"))
    for x in items:
        if x.get("source") is None:
            side = route(x)
            if side:
                x.update(final=x["a"] if side == "8080" else x["b"], pick=side, source="auto")
    n_auto = sum(x.get("source") == "auto" for x in items)
    n_ask = sum(x.get("source") is None for x in items)
    print(f"자동 채택 {n_auto}곳, 물어볼 곳 {n_ask}곳")
    app = Review(items, args.out, args.diffs.parent)
    app.save()
    app.mainloop()


if __name__ == "__main__":
    main()
