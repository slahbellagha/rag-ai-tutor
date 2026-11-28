"""The tutor agent, as a LangGraph state machine.

    START -> condense -> retrieve -> generate -> END

* condense : rewrites a follow-up ("et pourquoi ?") into a standalone question, using the chat history
* retrieve : hybrid BM25 + vector search over the course
* generate : answers ONLY from the retrieved passages, cites them as [Source n], or refuses

Conversation memory is stored per (student, course) thread in SQLite, so the tutor remembers
what the student asked before, even after a restart.
"""

import re
import sqlite3
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .config import settings
from .llm import clean, get_chat_model
from .retrieval import Hit, format_context, retrieve

NOT_FOUND = "NON_TROUVE"
REFUSAL_TEXT = (
    "Je ne trouve pas cette information dans le cours. "
    "Reformule ta question ou demande-moi quelque chose sur le contenu du cours."
)
HISTORY_TURNS = 6
# Matches "[Source 1]", "[Source 1 | page 3]", "[Sources 1, 2]", "[source 2, p. 4]"; keeps only the source numbers
_CITATION_RE = re.compile(r"\[Sources? ((?:\d+\s*(?:,|et|and)?\s*)+)(?:[|,;][^\]]*)?\]", re.IGNORECASE)

SYSTEM_PROMPT = f"""Tu es un tuteur pédagogique bienveillant. Tu aides un étudiant à comprendre SON cours.

Règles strictes :
1. Réponds UNIQUEMENT à partir des extraits du cours fournis ci-dessous. N'utilise aucune connaissance extérieure.
2. Après chaque phrase qui utilise un extrait, cite-le sous la forme [Source n].
3. Si les extraits ne permettent pas de répondre, réponds exactement : {NOT_FOUND}
4. Réponds en français, de façon claire et concise (5 phrases maximum).
5. N'invente JAMAIS d'exemple, de chiffre ou de cas concret. Tu peux reprendre un exemple uniquement s'il figure
   dans les extraits ; sinon, n'en donne pas. N'ajoute aucune explication qui ne soit pas dans les extraits.
6. Tiens compte de l'historique de la conversation pour adapter ton explication au niveau de l'étudiant.

Extraits du cours :
{{context}}"""

CONDENSE_PROMPT = """Voici une conversation entre un étudiant et son tuteur, puis une nouvelle question de l'étudiant.
Réécris la nouvelle question pour qu'elle soit compréhensible seule (remplace les pronoms par ce qu'ils désignent).
Réponds uniquement par la question réécrite.

Conversation :
{history}

Nouvelle question : {question}"""


class TutorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    course_id: str
    question: str
    search_query: str
    hits: list[dict]
    answer: str
    sources: list[dict]
    refused: bool


def _history(messages: list[AnyMessage]) -> list[AnyMessage]:
    # Everything before the current question, limited to the last few turns
    return messages[:-1][-HISTORY_TURNS * 2 :]


def condense(state: TutorState) -> TutorState:
    history = _history(state["messages"])
    if not history:
        return {"search_query": state["question"]}
    transcript = "\n".join(f"{'Étudiant' if isinstance(m, HumanMessage) else 'Tuteur'} : {m.content}" for m in history)
    rewritten = get_chat_model(0).invoke(CONDENSE_PROMPT.format(history=transcript, question=state["question"]))
    return {"search_query": clean(rewritten.content) or state["question"]}


def retrieve_node(state: TutorState) -> TutorState:
    hits = retrieve(state["course_id"], state["search_query"])
    return {"hits": [h.__dict__ for h in hits]}


def generate(state: TutorState) -> TutorState:
    hits = [Hit(**h) for h in state.get("hits", [])]
    if not hits:
        return {"answer": REFUSAL_TEXT, "sources": [], "refused": True, "messages": [AIMessage(REFUSAL_TEXT)]}

    prompt = [SystemMessage(SYSTEM_PROMPT.format(context=format_context(hits)))]
    prompt += _history(state["messages"])
    prompt.append(HumanMessage(state["question"]))
    answer = clean(get_chat_model(0.2).invoke(prompt).content)

    if NOT_FOUND in answer or not answer:
        return {"answer": REFUSAL_TEXT, "sources": [], "refused": True, "messages": [AIMessage(REFUSAL_TEXT)]}

    # Models sometimes write "[Source 1 | page 3]" or "[Sources 1, 2]": normalise every variant to "[Source n]"
    answer = _CITATION_RE.sub(lambda m: " ".join(f"[Source {n}]" for n in re.findall(r"\d+", m.group(1))), answer)
    cited = sorted({int(n) for n in re.findall(r"\[Source (\d+)\]", answer) if 0 < int(n) <= len(hits)})
    sources = [
        {"n": n, "page": hits[n - 1].page, "excerpt": hits[n - 1].text[:300], "chunk_id": hits[n - 1].chunk_id}
        for n in cited
    ]
    # Sources are stored on the message itself so the conversation history keeps its citations
    return {
        "answer": answer,
        "sources": sources,
        "refused": False,
        "messages": [AIMessage(answer, additional_kwargs={"sources": sources})],
    }


def _build_graph():
    g = StateGraph(TutorState)
    g.add_node("condense", condense)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate)
    g.add_edge(START, "condense")
    g.add_edge("condense", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    conn = sqlite3.connect(settings.data_dir / "memory.sqlite", check_same_thread=False)
    return g.compile(checkpointer=SqliteSaver(conn))


graph = _build_graph()


def ask(course_id: str, student_id: str, question: str) -> dict:
    config = {"configurable": {"thread_id": f"{student_id}:{course_id}"}}
    out = graph.invoke(
        {"messages": [HumanMessage(question)], "course_id": course_id, "question": question},
        config=config,
    )
    return {
        "answer": out["answer"],
        "sources": out.get("sources", []),
        "refused": out.get("refused", False),
        "grounded": bool(out.get("sources")) and not out.get("refused", False),
        "search_query": out.get("search_query", question),
        "context": out.get("hits", []),
    }


def history(course_id: str, student_id: str) -> list[dict]:
    config = {"configurable": {"thread_id": f"{student_id}:{course_id}"}}
    snap = graph.get_state(config)
    msgs = snap.values.get("messages", []) if snap and snap.values else []
    return [
        {
            "role": "student" if isinstance(m, HumanMessage) else "tutor",
            "content": m.content,
            "sources": m.additional_kwargs.get("sources", []),
            "refused": m.content == REFUSAL_TEXT,
        }
        for m in msgs
    ]


def reset(course_id: str, student_id: str) -> None:
    graph.checkpointer.delete_thread(f"{student_id}:{course_id}")
