"""Course ingestion: file -> pages -> chunks -> vector store + keyword index."""

import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import settings
from .llm import get_embeddings

REGISTRY = settings.data_dir / "courses.json"
CHROMA_DIR = settings.data_dir / "chroma"
CHUNKS_DIR = settings.data_dir / "chunks"
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Course:
    id: str
    title: str
    filename: str
    pages: int
    chunks: int
    created_at: str


def _load_registry() -> dict[str, dict]:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    return {}


def _save_registry(reg: dict[str, dict]) -> None:
    REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def list_courses() -> list[Course]:
    return [Course(**c) for c in _load_registry().values()]


def get_course(course_id: str) -> Course | None:
    c = _load_registry().get(course_id)
    return Course(**c) if c else None


def _extract_pages(filename: str, raw: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs. Text files are split into pseudo-pages on form feeds."""
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(BytesIO(raw))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    text = raw.decode("utf-8", errors="replace")
    return [(i + 1, part) for i, part in enumerate(text.split("\f"))]


def _normalise(text: str) -> str:
    text = text.replace("­", "")  # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)  # words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def vector_store(course_id: str) -> Chroma:
    return Chroma(
        collection_name=f"course_{course_id}",
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_chunks(course_id: str) -> list[Document]:
    path = CHUNKS_DIR / f"{course_id}.json"
    if not path.exists():
        return []
    return [Document(page_content=c["text"], metadata=c["metadata"]) for c in json.loads(path.read_text(encoding="utf-8"))]


def ingest(filename: str, raw: bytes, title: str | None = None) -> Course:
    pages = [(n, _normalise(t)) for n, t in _extract_pages(filename, raw)]
    pages = [(n, t) for n, t in pages if t]
    if not pages:
        raise ValueError("No text could be extracted from this file (scanned PDF?)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    course_id = uuid.uuid4().hex[:10]
    docs: list[Document] = []
    for page_no, text in pages:
        for piece in splitter.split_text(text):
            docs.append(
                Document(
                    page_content=piece,
                    metadata={"course_id": course_id, "page": page_no, "chunk_id": f"{course_id}-{len(docs)}"},
                )
            )

    vector_store(course_id).add_documents(docs, ids=[d.metadata["chunk_id"] for d in docs])
    (CHUNKS_DIR / f"{course_id}.json").write_text(
        json.dumps([{"text": d.page_content, "metadata": d.metadata} for d in docs], ensure_ascii=False),
        encoding="utf-8",
    )

    course = Course(
        id=course_id,
        title=title or Path(filename).stem,
        filename=filename,
        pages=len(pages),
        chunks=len(docs),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    reg = _load_registry()
    reg[course_id] = asdict(course)
    _save_registry(reg)
    return course
