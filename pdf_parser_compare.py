"""policy.pdf 랜덤 10페이지(38·78쪽 포함)를 3개 파서로 Markdown 변환해 비교 HTML을 만든다.

- 파서: pymupdf4llm, Docling(기본 파이프라인), MarkItDown
- 실행 환경: CPU 전용, VLM/OCR 없음 (Docling do_ocr=False, pymupdf4llm은 OCR 미사용)
- 페이지 선택: random.Random(SEED) 고정
"""

import base64
import html
import json
import os
import random
import tempfile
import time
from pathlib import Path

import fitz  # PyMuPDF
import pymupdf4llm
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from markitdown import MarkItDown

BASE = Path(__file__).resolve().parent
PDF_PATH = BASE / "policy.pdf"
OUT_PATH = BASE / "pdf_parser_compare.html"

SEED = 42
N_PAGES = 10
FIXED_PAGES = [38, 78]  # 1-indexed, 반드시 포함
RENDER_DPI = 120


def pick_pages(total: int) -> list[int]:
    pool = [p for p in range(1, total + 1) if p not in FIXED_PAGES]
    rnd = random.Random(SEED)
    chosen = FIXED_PAGES + rnd.sample(pool, N_PAGES - len(FIXED_PAGES))
    return sorted(chosen)


def render_png_b64(doc: fitz.Document, pno: int) -> str:
    pix = doc[pno].get_pixmap(dpi=RENDER_DPI)
    return base64.b64encode(pix.tobytes("png")).decode("ascii")


def single_page_pdf_bytes(doc: fitz.Document, pno: int) -> bytes:
    out = fitz.open()
    out.insert_pdf(doc, from_page=pno, to_page=pno)
    data = out.tobytes()
    out.close()
    return data


# ---------- 파서 ----------

def parse_pymupdf4llm(doc: fitz.Document, pno: int) -> str:
    return pymupdf4llm.to_markdown(doc, pages=[pno], show_progress=False)


def make_docling_converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device="cpu")
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def parse_docling(converter: DocumentConverter, pno: int) -> str:
    result = converter.convert(str(PDF_PATH), page_range=(pno + 1, pno + 1))
    return result.document.export_to_markdown()


def make_markitdown() -> MarkItDown:
    return MarkItDown()


def parse_markitdown(md: MarkItDown, pdf_bytes: bytes) -> str:
    # MarkItDown은 페이지 단위 API가 없어서 1페이지짜리 PDF를 넘긴다.
    fd, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(pdf_bytes)
        return md.convert(path).text_content
    finally:
        os.unlink(path)


def timed(fn, *args):
    t0 = time.perf_counter()
    try:
        text = fn(*args)
        err = None
    except Exception as e:  # 파서 실패도 결과로 남긴다
        text, err = "", f"{type(e).__name__}: {e}"
    return {"text": text or "", "seconds": round(time.perf_counter() - t0, 3), "error": err}


# ---------- HTML ----------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>PDF 파서 비교 - policy.pdf</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, "Malgun Gothic", sans-serif; background: #f4f5f7; color: #222; }
  header { position: sticky; top: 0; z-index: 10; background: #1f2937; color: #fff; padding: 10px 16px;
           display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  header h1 { font-size: 16px; margin: 0 16px 0 0; }
  header button { padding: 6px 12px; border: 0; border-radius: 4px; cursor: pointer; }
  header input { width: 80px; padding: 5px; border-radius: 4px; border: 0; }
  #status { font-size: 13px; color: #d1d5db; }
  #msg { color: #fca5a5; font-size: 13px; }
  main { display: grid; grid-template-columns: 1fr 3fr; gap: 12px; padding: 12px; height: calc(100vh - 60px); }
  .panel { background: #fff; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; display: flex; flex-direction: column; min-height: 0; }
  .panel h2 { font-size: 13px; margin: 0; padding: 8px 10px; background: #e5e7eb; }
  .page-img { overflow: auto; flex: 1; }
  .page-img img { width: 100%; display: block; }
  .parsers { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; min-height: 0; }
  .parser { display: flex; flex-direction: column; min-height: 0; background: #fff; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; }
  .parser .head { padding: 8px 10px; background: #e5e7eb; font-size: 13px; }
  .parser .head b { font-size: 14px; }
  .parser .meta { color: #4b5563; margin-top: 2px; }
  .parser .err { color: #b91c1c; }
  .parser pre { margin: 0; padding: 10px; overflow: auto; flex: 1; white-space: pre-wrap; word-break: break-word;
                font-size: 12.5px; line-height: 1.5; font-family: "SF Mono", Menlo, Consolas, monospace; }
  footer { font-size: 12px; color: #6b7280; padding: 0 12px 10px; }
</style>
</head>
<body>
<header>
  <h1>policy.pdf 파서 비교</h1>
  <button id="prev">◀ 이전</button>
  <label>페이지 <input id="pageInput" type="number" min="1"></label>
  <button id="go">이동</button>
  <button id="next">다음 ▶</button>
  <span id="status"></span>
  <span id="msg"></span>
</header>
<main>
  <section class="panel">
    <h2>원본 PDF 페이지</h2>
    <div class="page-img"><img id="pageImg" alt="원본 페이지"></div>
  </section>
  <section class="parsers" id="parsers"></section>
</main>
<footer>랜덤 쪽 (seed=__SEED__): __PAGES__ · 파서: pymupdf4llm / Docling / MarkItDown · CPU 전용, OCR 없음</footer>
<script>
const DATA = __DATA__;
const PARSERS = ["pymupdf4llm", "Docling", "MarkItDown"];
let idx = 0;

const $ = (id) => document.getElementById(id);

function render() {
  const d = DATA[idx];
  $("pageImg").src = "data:image/png;base64," + d.png;
  $("pageInput").value = d.page;
  $("status").textContent = `${idx + 1} / ${DATA.length} (선택 목록 기준)`;
  $("msg").textContent = "";
  const box = $("parsers");
  box.innerHTML = "";
  PARSERS.forEach((name) => {
    const r = d.results[name];
    const wrap = document.createElement("div");
    wrap.className = "parser";
    const head = document.createElement("div");
    head.className = "head";
    const errHtml = r.error ? `<div class="err">오류: ${escapeHtml(r.error)}</div>` : "";
    head.innerHTML = `<b>${name}</b><div class="meta">변환 시간: ${r.seconds.toFixed(3)} s · 글자 수: ${r.chars.toLocaleString()}자</div>${errHtml}`;
    const pre = document.createElement("pre");
    pre.textContent = r.text || "(결과 없음)";
    wrap.appendChild(head);
    wrap.appendChild(pre);
    box.appendChild(wrap);
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

function goToPage(pageNo) {
  const i = DATA.findIndex((d) => d.page === pageNo);
  if (i < 0) {
    $("msg").textContent = "선택되지 않은 쪽입니다. 목록: " + DATA.map((d) => d.page).join(", ");
    return;
  }
  idx = i;
  render();
}

$("prev").onclick = () => { if (idx > 0) { idx--; render(); } };
$("next").onclick = () => { if (idx < DATA.length - 1) { idx++; render(); } };
$("go").onclick = () => goToPage(parseInt($("pageInput").value, 10));
$("pageInput").addEventListener("keydown", (e) => { if (e.key === "Enter") goToPage(parseInt($("pageInput").value, 10)); });
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") $("prev").click();
  if (e.key === "ArrowRight") $("next").click();
});

render();
</script>
</body>
</html>
"""


def build_html(records: list[dict], pages: list[int]) -> str:
    data_json = json.dumps(records, ensure_ascii=False)
    data_json = data_json.replace("</", "<\\/")  # <script> 내부 안전 처리
    return (
        HTML_TEMPLATE.replace("__DATA__", data_json)
        .replace("__SEED__", str(SEED))
        .replace("__PAGES__", ", ".join(str(p) for p in pages))
    )


def main() -> None:
    doc = fitz.open(PDF_PATH)
    total = doc.page_count
    pages = pick_pages(total)
    print(f"총 {total}쪽 / 선택 쪽(1-indexed): {pages}")

    md = make_markitdown()
    converter = make_docling_converter()

    records = []
    for p in pages:
        pno = p - 1
        print(f"[{p}쪽] 변환 중...")
        png = render_png_b64(doc, pno)
        single = single_page_pdf_bytes(doc, pno)

        results = {
            "pymupdf4llm": timed(parse_pymupdf4llm, doc, pno),
            "Docling": timed(parse_docling, converter, pno),
            "MarkItDown": timed(parse_markitdown, md, single),
        }
        for name, r in results.items():
            r["chars"] = len(r["text"])
            print(f"   {name:<12} {r['seconds']:>8.3f}s  {r['chars']:>7}자  {'ERR' if r['error'] else ''}")

        records.append({"page": p, "png": png, "results": results})

    OUT_PATH.write_text(build_html(records, pages), encoding="utf-8")
    print(f"저장 완료: {OUT_PATH}")


if __name__ == "__main__":
    main()
