# Tuteur IA basé sur le RAG

[![tests](https://github.com/slahbellagha/rag-ai-tutor/actions/workflows/tests.yml/badge.svg)](https://github.com/slahbellagha/rag-ai-tutor/actions/workflows/tests.yml)

Un tuteur virtuel qui répond **uniquement à partir du contenu exact d'un cours**, cite les pages utilisées, refuse de répondre quand l'information n'est pas dans le cours, génère des **QCM calibrés sur la taxonomie de Bloom** et **corrige des réponses courtes** avec un feedback détaillé. La qualité est **mesurée** : fidélité, taux d'hallucination, refus corrects.

> An AI tutor grounded in course material: hybrid retrieval (BM25 + embeddings), a LangGraph agent with per-student memory, Bloom-calibrated quiz generation, short-answer grading, and an evaluation harness that measures faithfulness and hallucination rate. Runs fully offline with Ollama, or on a hosted LLM (Groq) with one setting.

## Fonctionnalités

| | |
|---|---|
| **Import de cours** | PDF, TXT ou Markdown → découpage en passages avec numéro de page → index vectoriel (Chroma) + index BM25 |
| **Tuteur ancré** | Agent LangGraph : réécriture des questions de suivi, récupération hybride, réponse avec citations `[Source n]` → pages, refus si hors cours |
| **Mémoire de l'étudiant** | Historique persistant par étudiant et par cours (checkpointer SQLite de LangGraph) |
| **QCM (Bloom)** | Se souvenir · Comprendre · Appliquer · Analyser · Évaluer, distracteurs plausibles, explication et page source |
| **Réponses courtes** | Note sur 10, verdict, feedback personnalisé, points manquants, pages du cours utilisées |
| **Évaluation** | hit@k, fidélité (LLM-as-judge), taux d'hallucination, faux refus, refus corrects, latence |
| **LLM interchangeable** | Ollama (local, gratuit, hors ligne) ou Groq (hébergé), une variable d'environnement |

## Architecture

```mermaid
flowchart TB
    subgraph Ingestion
        direction LR
        PDF[Cours PDF] --> Split[Découpage<br/>pages → passages]
        Split --> Emb[Embeddings bge-m3]
        Emb --> Chroma[(Chroma)]
        Split --> BM25[(Index BM25)]
    end
    subgraph Tuteur [Agent LangGraph]
        direction LR
        Q[Question] --> Condense[Réécriture<br/>avec l'historique]
        Condense --> Retrieve[Récupération hybride<br/>BM25 + dense, fusion RRF]
        Retrieve --> Generate[Réponse ancrée<br/>+ citations ou refus]
        Mem[(Mémoire SQLite)] <--> Condense
        Generate --> Mem
    end
    Chroma --> Retrieve
    BM25 --> Retrieve
    Generate --> UI[React]
```

**Pourquoi une recherche hybride ?** BM25 retrouve les termes exacts (définitions, sigles, formules) ; les embeddings retrouvent les reformulations (« rareté d'un mot » → IDF). La *Reciprocal Rank Fusion* fusionne les deux classements sans avoir à mettre leurs scores à la même échelle.

**Comment le tuteur évite d'halluciner ?**
1. Le prompt impose de répondre uniquement avec les extraits fournis et de citer chaque phrase.
2. Si les extraits ne suffisent pas, le modèle renvoie un marqueur que le backend transforme en refus explicite.
3. Seules les sources réellement citées sont renvoyées à l'interface, avec leur page.
4. Le script d'évaluation mesure la part des affirmations effectivement justifiées par le contexte.

## Démarrage rapide

Prérequis : [Ollama](https://ollama.com) et Docker.

```bash
ollama pull bge-m3            # embeddings multilingues
ollama pull qwen3:4b-instruct # GPU 4 Go ; qwen3:8b sur un GPU 8 Go
cp backend/.env.example backend/.env
docker compose up --build
```

Ouvrir http://localhost:8080, importer `samples/cours-recherche-information.pdf` et poser une question.

Pour utiliser Groq (plus rapide, meilleure qualité) : créer une clé sur https://console.groq.com/keys, puis dans `backend/.env` :

```
LLM_PROVIDER=groq
GROQ_API_KEY=...
```

### Sans Docker (développement)

```bash
# backend
cd backend
uv sync
uv run uvicorn app.main:app --reload

# frontend (autre terminal)
cd frontend
npm install
npm run dev          # http://localhost:5173
```

## Évaluation

16 questions sur le cours d'exemple : 13 dans le cours (avec la page attendue) et 3 hors sujet, qui doivent être refusées.

```bash
cd backend
uv run python -m eval.run_eval --course <course_id> --judge-model qwen3:8b
```

| Mesure | Définition |
|---|---|
| hit@k | part des questions où un passage de la bonne page est récupéré |
| Fidélité | part des affirmations de la réponse justifiées par le contexte (LLM juge) |
| Taux d'hallucination | part des réponses contenant au moins une affirmation non justifiée |
| Faux refus | part des questions du cours auxquelles le tuteur refuse de répondre |
| Refus corrects | part des questions hors cours correctement refusées |

### Résultats

Cours d'exemple, `qwen3:4b-instruct` en local (GPU 4 Go), juge = le même modèle. Détail par question dans [`backend/eval/results/`](backend/eval/results).

| Version | hit@k | Fidélité | Taux d'hallucination | Faux refus | Refus corrects | Latence |
|---|---|---|---|---|---|---|
| Prompt initial | 100 % | 79,0 % | 76,9 % | 0 % | 100 % | 24,4 s |
| Prompt sans exemples inventés | 100 % | 73,7 % | 76,9 % | 0 % | 100 % | 24,5 s |

Ce que l'évaluation a montré :

- **La récupération et les refus sont fiables** : le bon passage est retrouvé pour chaque question et les 3 questions hors cours sont refusées.
- **Le prompt initial poussait le modèle à inventer des exemples** absents du cours (12 réponses sur 13). Le prompt corrigé les supprime : 0 sur 13.
- **Le score de fidélité ne bouge pas pour autant** : les affirmations encore signalées sont des reformulations ou des déductions (« cela réduit le bruit dans l'index »). Un juge de 4B, identique au modèle évalué, est trop bruité pour trancher.
- **Prochaine étape** : un juge plus fort (`--judge-model qwen3:8b` ou Groq) pour séparer les vraies hallucinations des reformulations fidèles.

## API

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/api/courses` | importer un cours (multipart `file`) |
| `GET` | `/api/courses` | lister les cours |
| `POST` | `/api/tutor/chat` | `{course_id, student_id, message}` → réponse, sources, refus |
| `GET` / `DELETE` | `/api/tutor/history` | lire / effacer la mémoire d'un étudiant |
| `POST` | `/api/quiz/generate` | `{course_id, level, n, topic?}` → QCM |
| `POST` | `/api/quiz/grade` | `{course_id, question, answer}` → note et feedback |

Documentation interactive : http://localhost:8000/docs

## Stack

FastAPI · LangChain · LangGraph · Chroma · BM25 (rank-bm25) · Ollama (bge-m3, Qwen3) · Groq · React 19 · Vite · Docker

## Auteurs

Projet réalisé en binôme :

- **Slah Eddine Bellagha** — [@slahbellagha](https://github.com/slahbellagha)
- **Youssef** — [@YoussefBhh](https://github.com/YoussefBhh)

Le détail des contributions est visible dans l'historique Git et les pull requests. Voir [CONTRIBUTING.md](CONTRIBUTING.md) pour le mode de travail.

## Pistes d'amélioration

- Difficulté adaptative par IRT (modèle de Rasch) à partir des résultats aux QCM
- Reranker cross-encoder après la fusion RRF
- pgvector / PostgreSQL à la place de Chroma, rôles enseignant / étudiant
- Réponses en streaming
