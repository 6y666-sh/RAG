"""policy.pdf 36~45쪽을 Docling(CPU, VLM·OCR 없음, 기본 파이프라인)으로 파싱해 md/pNNN.md로 저장한다."""

from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

BASE = Path(__file__).resolve().parent
PDF_PATH = BASE / "policy.pdf"
MD_DIR = BASE / "md"
PAGES = range(36, 46)  # 1-indexed, 36~45쪽


def make_converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.accelerator_options = AcceleratorOptions(device="cpu")
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def main() -> None:
    MD_DIR.mkdir(exist_ok=True)
    conv = make_converter()
    for p in PAGES:
        res = conv.convert(str(PDF_PATH), page_range=(p, p))
        md = res.document.export_to_markdown()
        out = MD_DIR / f"p{p:03d}.md"
        out.write_text(md, encoding="utf-8")
        print(f"{out.name}: {len(md)}자")


if __name__ == "__main__":
    main()
