from dataclasses import asdict

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import courses, quiz, tutor
from .llm import model_label

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED = (".pdf", ".txt", ".md")

app = FastAPI(title="RAG AI Tutor", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
api = APIRouter(prefix="/api")


def _require_course(course_id: str) -> None:
    if not courses.get_course(course_id):
        raise HTTPException(404, "Course not found")


@api.get("/health")
def health():
    return {"status": "ok", "llm": model_label()}


@api.get("/courses")
def list_courses():
    return [asdict(c) for c in courses.list_courses()]


@api.post("/courses", status_code=201)
async def upload_course(file: UploadFile = File(...), title: str | None = Form(None)):
    name = file.filename or "cours.pdf"
    if not name.lower().endswith(ALLOWED):
        raise HTTPException(400, f"Only {', '.join(ALLOWED)} files are supported")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 20 MB)")
    try:
        return asdict(courses.ingest(name, raw, title))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class ChatIn(BaseModel):
    course_id: str
    student_id: str = Field(default="demo", max_length=64)
    message: str = Field(min_length=1, max_length=2000)


@api.post("/tutor/chat")
def chat(body: ChatIn):
    _require_course(body.course_id)
    result = tutor.ask(body.course_id, body.student_id, body.message)
    result.pop("context", None)
    return result


@api.get("/tutor/history")
def chat_history(course_id: str, student_id: str = "demo"):
    _require_course(course_id)
    return tutor.history(course_id, student_id)


@api.delete("/tutor/history", status_code=204)
def reset_history(course_id: str, student_id: str = "demo"):
    tutor.reset(course_id, student_id)


class QuizIn(BaseModel):
    course_id: str
    level: quiz.BloomLevel = "comprendre"
    n: int = Field(default=3, ge=1, le=10)
    topic: str | None = None


@api.post("/quiz/generate")
def generate_quiz(body: QuizIn):
    _require_course(body.course_id)
    try:
        return quiz.generate_mcq(body.course_id, body.level, body.n, body.topic or None)
    except ValueError as exc:
        raise HTTPException(502, str(exc)) from exc


class GradeIn(BaseModel):
    course_id: str
    question: str = Field(min_length=1, max_length=1000)
    answer: str = Field(min_length=1, max_length=3000)


@api.post("/quiz/grade")
def grade(body: GradeIn):
    _require_course(body.course_id)
    try:
        return quiz.grade_answer(body.course_id, body.question, body.answer)
    except ValueError as exc:
        raise HTTPException(502, str(exc)) from exc


app.include_router(api)
