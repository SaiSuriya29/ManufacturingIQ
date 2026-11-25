import re
from pathlib import Path

import camelot
import pymupdf
from langchain_core.documents import Document
from tqdm.auto import tqdm

from src.config import RAW_DATA_DIR


def format_table(table) -> str:
    rows = table.df.fillna("").values.tolist()
    rows = [
        [re.sub(r"\s+", " ", str(cell)).strip() for cell in row]
        for row in rows
    ]
    rows = [row for row in rows if any(row)]
    return "\n".join(" | ".join(row) for row in rows)


def load_pdf(pdf_path: str | Path, raw_data_dir: str | Path = RAW_DATA_DIR) -> list[Document]:
    pdf_path = Path(pdf_path)
    raw_data_dir = Path(raw_data_dir)
    category = pdf_path.relative_to(raw_data_dir).parent.name
    documents = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text().strip()
            if page_text:
                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "source": str(pdf_path),
                            "source_name": pdf_path.name,
                            "page": page_number,
                            "content_type": "text",
                            "category": category,
                            "extraction_method": "pymupdf",
                        },
                    )
                )

    try:
        tables = camelot.read_pdf(
            str(pdf_path),
            pages="all",
            flavor="lattice",
        )
    except Exception as error:
        print(f"Table extraction skipped for {pdf_path.name}: {error}")
        return documents

    for table_number, table in enumerate(tables, start=1):
        table_text = format_table(table)
        if table_text:
            documents.append(
                Document(
                    page_content=table_text,
                    metadata={
                        "source": str(pdf_path),
                        "source_name": pdf_path.name,
                        "page": int(table.parsing_report["page"]),
                        "content_type": "table",
                        "table_number": table_number,
                        "category": category,
                        "extraction_method": "camelot",
                    },
                )
            )

    return documents


def load_documents(
    raw_data_dir: str | Path = RAW_DATA_DIR,
) -> tuple[list[Path], list[Document]]:
    raw_data_dir = Path(raw_data_dir)
    if not raw_data_dir.is_dir():
        raise FileNotFoundError(f"PDF folder not found: {raw_data_dir}")

    pdf_files = sorted(raw_data_dir.rglob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files were found in {raw_data_dir}")

    documents = []
    for pdf_file in tqdm(pdf_files, desc="Reading PDFs"):
        try:
            documents.extend(load_pdf(pdf_file, raw_data_dir))
        except Exception as error:
            print(f"Skipped {pdf_file.name}: {error}")

    if not documents:
        raise ValueError("No readable PDF text or tables were extracted.")

    return pdf_files, documents
