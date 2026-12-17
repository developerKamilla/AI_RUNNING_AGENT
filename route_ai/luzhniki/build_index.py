"""Download official documents and build a page-level index locally."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import quote

from pypdf import PdfReader
from bs4 import BeautifulSoup
import re

ROOT = Path(__file__).parent
ACCESS_TERMS = r"пешеход|проход\w*|кпп|пункт\w* пропуск\w*|режим\w* (?:работ|доступ|посещ)|закрыт|перекрыт|вход\w*|маршрут\w*"
TERRITORY_TERMS = r"территори|лужник|павильон|набережн|сооружени"


def recognize(pdf, pages, executable):
    with tempfile.NamedTemporaryFile(suffix=".pdf") as handle:
        handle.write(pdf)
        handle.flush()
        result = subprocess.run([str(executable), handle.name, "0"], capture_output=True,
                                check=True, timeout=max(30, pages * 5))
        return json.loads(result.stdout)


def fetch_web(source):
    try:
        result = subprocess.run(["curl", "-fLsS", "--max-time", "15", source["url"]],
                                capture_output=True, check=True, timeout=17)
    except (OSError, subprocess.SubprocessError):
        return None
    soup = BeautifulSoup(result.stdout, "html.parser")
    content = soup.find("main") or soup.find("article") or soup.body
    if content is None:
        return None
    for element in content.select("header, nav, footer, script, style, form, noscript"):
        if element.parent:
            element.decompose()
    text = " ".join(content.get_text(" ", strip=True).split())
    if len(text) < 350 or not re.search(ACCESS_TERMS, text, re.I):
        return None
    return {**source, "page": None, "text": text}


def build(output, ocr=None):
    sources = json.loads((ROOT / "pdf_sources.json").read_text())
    rows, seen = [], set()
    for source in sources:
        try:
            url = quote(source["url"], safe=":/%")
            response = subprocess.run(["curl", "-fLsS", "--max-time", "20", url],
                                      capture_output=True, check=True, timeout=22)
            book = PdfReader(io.BytesIO(response.stdout))
            before = len(rows)
            texts = [page.extract_text() or "" for page in book.pages]
            if ocr and any(len(text) < 350 for text in texts):
                scans = recognize(response.stdout, len(texts), ocr)
                texts = [text if len(text) >= 350 else scan for text, scan in zip(texts, scans, strict=True)]
            for number, value in enumerate(texts, 1):
                text = " ".join(value.split())
                if (len(text) < 350 or text in seen or not re.search(ACCESS_TERMS, text, re.I)
                        or not re.search(TERRITORY_TERMS, text, re.I)):
                    continue
                seen.add(text)
                rows.append({**source, "url": f"{url}#page={number}", "page": number, "text": text})
            print(f"{source['id']}: {len(rows)-before}/{len(book.pages)} страниц-кандидатов", flush=True)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            print(f"{source['id']}: {type(error).__name__}", flush=True)
    pdf_count = len(rows)
    web_sources = json.loads((ROOT / "sources.json").read_text())
    with ThreadPoolExecutor(max_workers=5) as pool:
        for row in pool.map(fetch_web, web_sources):
            if row and row["text"] not in seen:
                seen.add(row["text"])
                rows.append(row)
    print(f"Страниц PDF: {pdf_count}; веб-страниц: {len(rows) - pdf_count}")
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Страниц-кандидатов после фильтра: {len(rows)}")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "page_index.local.json")
    parser.add_argument("--minimum", type=int, default=50)
    parser.add_argument("--ocr", type=Path, help="Optional compiled macOS PDFKit/Vision helper")
    args = parser.parse_args()
    raise SystemExit(build(args.output, args.ocr) < args.minimum)
