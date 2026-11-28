import { useEffect, useRef, useState } from "react";
import { api } from "./api.js";

const STUDENT_ID = "demo";

const BLOOM_LEVELS = [
  ["se_souvenir", "Se souvenir"],
  ["comprendre", "Comprendre"],
  ["appliquer", "Appliquer"],
  ["analyser", "Analyser"],
  ["evaluer", "Évaluer"],
];

export default function App() {
  const [courses, setCourses] = useState([]);
  const [courseId, setCourseId] = useState(null);
  const [tab, setTab] = useState("tutor");
  const [llm, setLlm] = useState("");
  const [error, setError] = useState("");

  const refresh = async (selectId) => {
    const list = await api.courses();
    setCourses(list);
    setCourseId((current) => selectId ?? current ?? list[0]?.id ?? null);
  };

  useEffect(() => {
    api.health().then((h) => setLlm(h.llm)).catch(() => setError("Backend injoignable sur /api"));
    refresh().catch(() => {});
  }, []);

  const course = courses.find((c) => c.id === courseId);

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>Tuteur IA</h1>
        <p className="muted small">RAG ancré sur ton cours</p>
        <Upload onUploaded={(c) => refresh(c.id)} onError={setError} />
        <h2>Cours</h2>
        {courses.length === 0 && <p className="muted small">Aucun cours. Importe un PDF.</p>}
        <ul className="course-list">
          {courses.map((c) => (
            <li key={c.id}>
              <button className={c.id === courseId ? "course active" : "course"} onClick={() => setCourseId(c.id)}>
                <span>{c.title}</span>
                <span className="muted small">
                  {c.pages} pages · {c.chunks} passages
                </span>
              </button>
            </li>
          ))}
        </ul>
        {llm && <p className="muted small model">Modèle : {llm}</p>}
      </aside>

      <main className="main">
        {error && (
          <div className="error" onClick={() => setError("")}>
            {error}
          </div>
        )}
        {!course ? (
          <div className="empty">Importe un cours pour commencer.</div>
        ) : (
          <>
            <header className="tabs">
              <h2>{course.title}</h2>
              <nav>
                <button className={tab === "tutor" ? "tab active" : "tab"} onClick={() => setTab("tutor")}>
                  Tuteur
                </button>
                <button className={tab === "quiz" ? "tab active" : "tab"} onClick={() => setTab("quiz")}>
                  Quiz
                </button>
              </nav>
            </header>
            {tab === "tutor" ? (
              <Tutor key={course.id} courseId={course.id} onError={setError} />
            ) : (
              <Quiz key={course.id} courseId={course.id} onError={setError} />
            )}
          </>
        )}
      </main>
    </div>
  );
}

function Upload({ onUploaded, onError }) {
  const [busy, setBusy] = useState(false);
  const input = useRef(null);

  const onChange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    try {
      onUploaded(await api.upload(file));
    } catch (err) {
      onError(`Import impossible : ${err.message}`);
    } finally {
      setBusy(false);
      input.current.value = "";
    }
  };

  return (
    <label className={busy ? "upload busy" : "upload"}>
      <input ref={input} type="file" accept=".pdf,.txt,.md" onChange={onChange} disabled={busy} hidden />
      {busy ? "Indexation en cours…" : "+ Importer un cours (PDF)"}
    </label>
  );
}

function Tutor({ courseId, onError }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const bottom = useRef(null);

  useEffect(() => {
    api
      .history(courseId, STUDENT_ID)
      .then((h) => setMessages(h.map((m) => ({ role: m.role, content: m.content }))))
      .catch(() => {});
  }, [courseId]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  const send = async (e) => {
    e.preventDefault();
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    setMessages((m) => [...m, { role: "student", content: text }]);
    setBusy(true);
    try {
      const r = await api.chat(courseId, STUDENT_ID, text);
      setMessages((m) => [...m, { role: "tutor", content: r.answer, sources: r.sources, refused: r.refused }]);
    } catch (err) {
      onError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const reset = async () => {
    await api.resetHistory(courseId, STUDENT_ID);
    setMessages([]);
  };

  return (
    <section className="chat">
      <div className="messages">
        {messages.length === 0 && (
          <div className="hint">
            Pose une question sur le cours. Le tuteur répond uniquement à partir du cours et cite les pages utilisées.
          </div>
        )}
        {messages.map((m, i) => (
          <Message key={i} {...m} />
        ))}
        {busy && <div className="bubble tutor muted">Le tuteur réfléchit…</div>}
        <div ref={bottom} />
      </div>
      <form className="composer" onSubmit={send}>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ex. : Que mesure l'IDF ?" />
        <button disabled={busy || !input.trim()}>Envoyer</button>
        <button type="button" className="ghost" onClick={reset} title="Effacer la mémoire de la conversation">
          Nouvelle session
        </button>
      </form>
    </section>
  );
}

function Message({ role, content, sources = [], refused }) {
  return (
    <div className={`bubble ${role}${refused ? " refused" : ""}`}>
      <p>{content}</p>
      {sources.length > 0 && (
        <div className="sources">
          {sources.map((s) => (
            <details key={s.n}>
              <summary>
                Source {s.n} · page {s.page}
              </summary>
              <blockquote>{s.excerpt}…</blockquote>
            </details>
          ))}
        </div>
      )}
    </div>
  );
}

function Quiz({ courseId, onError }) {
  const [mode, setMode] = useState("mcq");
  return (
    <section className="quiz">
      <div className="segmented">
        <button className={mode === "mcq" ? "active" : ""} onClick={() => setMode("mcq")}>
          QCM
        </button>
        <button className={mode === "short" ? "active" : ""} onClick={() => setMode("short")}>
          Réponse courte
        </button>
      </div>
      {mode === "mcq" ? <Mcq courseId={courseId} onError={onError} /> : <ShortAnswer courseId={courseId} onError={onError} />}
    </section>
  );
}

function Mcq({ courseId, onError }) {
  const [level, setLevel] = useState("comprendre");
  const [topic, setTopic] = useState("");
  const [n, setN] = useState(3);
  const [questions, setQuestions] = useState([]);
  const [picked, setPicked] = useState({});
  const [busy, setBusy] = useState(false);

  const generate = async (e) => {
    e.preventDefault();
    setBusy(true);
    setPicked({});
    try {
      setQuestions((await api.quiz(courseId, level, Number(n), topic.trim() || null)).questions);
    } catch (err) {
      onError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const answered = Object.keys(picked).length;
  const correct = questions.filter((q, i) => picked[i] === q.answer_index).length;

  return (
    <>
      <form className="toolbar" onSubmit={generate}>
        <label>
          Niveau de Bloom
          <select value={level} onChange={(e) => setLevel(e.target.value)}>
            {BLOOM_LEVELS.map(([v, l]) => (
              <option key={v} value={v}>
                {l}
              </option>
            ))}
          </select>
        </label>
        <label>
          Thème (optionnel)
          <input value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="ex. BM25" />
        </label>
        <label>
          Questions
          <input type="number" min="1" max="10" value={n} onChange={(e) => setN(e.target.value)} />
        </label>
        <button disabled={busy}>{busy ? "Génération…" : "Générer le QCM"}</button>
      </form>

      {questions.length > 0 && answered === questions.length && (
        <div className="score">
          Score : {correct} / {questions.length}
        </div>
      )}

      {questions.map((q, i) => (
        <article key={i} className="card">
          <h3>
            {i + 1}. {q.question}
          </h3>
          <div className="options">
            {q.options.map((opt, j) => {
              const done = picked[i] !== undefined;
              const cls = !done ? "" : j === q.answer_index ? "right" : j === picked[i] ? "wrong" : "";
              return (
                <button key={j} className={`option ${cls}`} disabled={done} onClick={() => setPicked((p) => ({ ...p, [i]: j }))}>
                  {opt}
                </button>
              );
            })}
          </div>
          {picked[i] !== undefined && (
            <p className="explanation">
              {q.explanation}
              {q.source_page && <span className="muted"> (page {q.source_page})</span>}
            </p>
          )}
        </article>
      ))}
    </>
  );
}

function ShortAnswer({ courseId, onError }) {
  const [question, setQuestion] = useState("Qu'est-ce que le rappel en recherche d'information ?");
  const [answer, setAnswer] = useState("");
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setResult(null);
    try {
      setResult(await api.grade(courseId, question, answer));
    } catch (err) {
      onError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <form className="card short" onSubmit={submit}>
      <label>
        Question
        <input value={question} onChange={(e) => setQuestion(e.target.value)} />
      </label>
      <label>
        Ta réponse
        <textarea rows={4} value={answer} onChange={(e) => setAnswer(e.target.value)} placeholder="Réponds avec tes mots…" />
      </label>
      <button disabled={busy || !answer.trim() || !question.trim()}>{busy ? "Correction…" : "Corriger"}</button>
      {result && (
        <div className={`grade ${result.verdict}`}>
          <div className="grade-head">
            <strong>{result.score}/10</strong> <span>{result.verdict}</span>
          </div>
          <p>{result.feedback}</p>
          {result.missing_points?.length > 0 && (
            <>
              <p className="muted small">Points manquants :</p>
              <ul>
                {result.missing_points.map((p, i) => (
                  <li key={i}>{p}</li>
                ))}
              </ul>
            </>
          )}
          <p className="muted small">Pages du cours utilisées : {result.source_pages.join(", ")}</p>
        </div>
      )}
    </form>
  );
}
