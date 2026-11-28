"""Quiz generation calibrated on Bloom's taxonomy, and grading of short answers with feedback."""

import random
from typing import Literal

from pydantic import BaseModel, Field

from .courses import load_chunks
from .jsonllm import ask_json
from .retrieval import Hit, format_context, retrieve

BloomLevel = Literal["se_souvenir", "comprendre", "appliquer", "analyser", "evaluer"]

BLOOM = {
    "se_souvenir": "Se souvenir : restituer un fait, une définition ou un terme exactement comme dans le cours.",
    "comprendre": "Comprendre : expliquer, reformuler ou reconnaître un exemple d'une notion du cours.",
    "appliquer": "Appliquer : utiliser une méthode ou une formule du cours sur un cas concret nouveau.",
    "analyser": "Analyser : comparer des notions, identifier des causes, distinguer ce qui est pertinent.",
    "evaluer": "Évaluer : juger la pertinence d'un choix ou d'une affirmation en s'appuyant sur le cours.",
}


class MCQ(BaseModel):
    question: str
    options: list[str] = Field(min_length=4, max_length=4)
    answer_index: int = Field(ge=0, le=3)
    explanation: str
    source_page: int | None = None
    bloom_level: str | None = None


class MCQSet(BaseModel):
    questions: list[MCQ]


class Grade(BaseModel):
    score: int = Field(ge=0, le=10)
    verdict: Literal["correct", "partiel", "incorrect"]
    feedback: str
    missing_points: list[str] = []


def _context_for(course_id: str, topic: str | None) -> list[Hit]:
    if topic:
        return retrieve(course_id, topic, k=4)
    chunks = load_chunks(course_id)
    if not chunks:
        return []
    start = random.randrange(max(1, len(chunks) - 3))
    return [
        Hit(text=c.page_content, page=c.metadata["page"], chunk_id=c.metadata["chunk_id"], score=0, dense_rank=None, bm25_rank=None)
        for c in chunks[start : start + 4]
    ]


def generate_mcq(course_id: str, level: BloomLevel = "comprendre", n: int = 3, topic: str | None = None) -> dict:
    hits = _context_for(course_id, topic)
    if not hits:
        raise ValueError("Course not found or empty")
    prompt = f"""Tu es un enseignant qui rédige un QCM à partir d'extraits de son cours.

Niveau de Bloom visé : {BLOOM[level]}

Consignes :
- Rédige exactement {n + 1} questions, en français, au niveau de Bloom visé.
- Chaque question a exactement 4 options, une seule correcte.
- Les mauvaises options (distracteurs) doivent être plausibles : des erreurs fréquentes d'étudiants, pas des absurdités.
- La bonne réponse doit être justifiée par les extraits. N'invente rien qui n'y figure pas.
- "explanation" explique pourquoi la bonne réponse est correcte, en citant l'idée du cours.
- "source_page" est le numéro de page de l'extrait utilisé.
- Varie la position de la bonne réponse.

Extraits du cours :
{format_context(hits)}

Réponds uniquement avec ce JSON :
{{"questions": [{{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "explanation": "...", "source_page": 1}}]}}"""
    result = ask_json(prompt, MCQSet, temperature=0.5)
    distinct = [q for q in result.questions if len({o.strip().lower() for o in q.options}) == 4]
    verified = _verify(distinct, hits)
    for q in verified:
        q.bloom_level = level
    return {
        "level": level,
        "questions": [q.model_dump() for q in verified[:n]],
        "rejected": len(result.questions) - len(verified),
    }


class _Answers(BaseModel):
    answers: list[int]


def _verify(questions: list[MCQ], hits: list[Hit]) -> list[MCQ]:
    """Quality control: answer each question blind from the course; keep only those whose answer key agrees.

    The generator sometimes marks the wrong option as correct. A second, independent pass catches most of these.
    """
    if not questions:
        return []
    listing = "\n\n".join(
        f"Question {i + 1} : {q.question}\n" + "\n".join(f"  {j}) {opt}" for j, opt in enumerate(q.options))
        for i, q in enumerate(questions)
    )
    prompt = f"""Réponds à ce QCM en t'appuyant uniquement sur les extraits du cours.
Pour chaque question, donne l'indice (0, 1, 2 ou 3) de la seule bonne option.

Extraits du cours :
{format_context(hits)}

{listing}

Réponds uniquement avec ce JSON (une valeur par question, dans l'ordre) :
{{"answers": [0]}}"""
    try:
        answers = ask_json(prompt, _Answers, temperature=0).answers
    except ValueError:
        return questions  # verifier unavailable: keep the questions rather than return nothing
    return [q for q, a in zip(questions, answers) if a == q.answer_index]


def grade_answer(course_id: str, question: str, student_answer: str) -> dict:
    hits = retrieve(course_id, question, k=4)
    if not hits:
        raise ValueError("Course not found or empty")
    prompt = f"""Tu corriges la réponse courte d'un étudiant. Base-toi UNIQUEMENT sur les extraits du cours.

Question : {question}
Réponse de l'étudiant : {student_answer}

Extraits du cours :
{format_context(hits)}

Barème : 10 = complète et exacte ; 5 = partiellement juste ; 0 = fausse ou hors sujet.
Le feedback s'adresse à l'étudiant (tutoiement), il est encourageant, précis, et dit comment améliorer la réponse.
"missing_points" liste uniquement les idées nécessaires pour répondre à CETTE question qui manquent dans la réponse
(liste vide si la réponse est complète). Ne mentionne pas les autres notions du cours.

Réponds uniquement avec ce JSON :
{{"score": 0, "verdict": "correct|partiel|incorrect", "feedback": "...", "missing_points": ["..."]}}"""
    grade = ask_json(prompt, Grade, temperature=0)
    return {**grade.model_dump(), "source_pages": sorted({h.page for h in hits})}
