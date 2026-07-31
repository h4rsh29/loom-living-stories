# Loom — A Story That Writes Itself Around Your Choices

> **IBM Bob AI Builders Challenge — July 2025**
> Theme: *Reimagine Creative Industries with AI*

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688.svg)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C.svg)](https://python.langchain.com/)
[![IBM watsonx Ready](https://img.shields.io/badge/IBM%20watsonx-ready-052FAD.svg)](https://www.ibm.com/watsonx)

---

## What Is Loom?

Loom is an AI-powered interactive fiction engine that generates a unique, coherent story in real time — shaped entirely by your choices. Every decision you make is remembered, every character evolves, and the narrative arc bends toward your ending.

It is **not** a chatbot with a story prompt. It is a structured, multi-chain AI pipeline that:

- Generates a full **character bible** before scene 1 (protagonist, villain, 2–3 supporting characters — each with motivation, weakness, goal, and secret)
- Writes each **scene as literary prose** (deep second-person, sensory immersion, explicit cliché ban)
- Runs a separate **memory-extraction pass** after every scene to maintain a persistent state object tracking: objective, events, characters + relationship scores (−5 → +5), locations, secrets, and inventory
- Produces **three structurally distinct choices** per scene (Safe / Balanced / Risky) with a choice-wording guard that prevents verb repetition
- Generates a **cinematic image prompt** for each scene, rendered via Pollinations AI
- Delivers a full **AI analytics dashboard** at story end: arc gauges, decision assessment, character relationship sparklines, inventory timeline, story DNA tags, and AI narrative reasoning blocks

---

## Architecture

```
Browser (public/index.html)
│
│   POST /api/generate-cast        ← once, before scene 1
│   POST /api/generate-scene       ← every turn (carries full state)
│   POST /api/update-memory        ← explicit re-sync after reload
│   POST /api/generate-analytics   ← once, at story end
│   POST /api/generate-title       ← fallback title generation
│   GET  /api/health               ← liveness probe
│
FastAPI  (main.py)
│
├── /api/generate-cast
│     cast_chain = cast_prompt | ChatOpenAI | PydanticOutputParser(StoryCast)
│
├── /api/generate-scene            ← two AI calls per turn
│   ├── Step 1: scene_chain        = scene_prompt  | model | PydanticOutputParser(SceneOutput)
│   └── Step 2: memory_chain       = memory_prompt | model | PydanticOutputParser(MemoryUpdateOutput)
│             └── _merge_memory()  ← deterministic server-side merge
│
├── /api/generate-analytics
│     analytics_chain = analytics_prompt | model | PydanticOutputParser(StoryAnalyticsOutput)
│
└── StaticFiles("/")  →  public/index.html
```

**Key design decision — stateless server, stateful client:**
The server holds no session data. The browser carries the full `state` object (history, memory, cast) and forwards it on every request. This makes the system trivially horizontally scalable and fully inspectable — every AI decision is reproducible from the forwarded payload.

---

## AI Pipeline Details

### Chain 1 — Cast Generation (`/api/generate-cast`)
Runs once per story. Produces a `StoryCast` with protagonist profile, villain, and 2–3 supporting characters. Each character has: name, age, personality, motivation, weakness, goal, and a narrator-only secret used for dramatic irony in subsequent scenes.

### Chain 2 — Scene Generation (`/api/generate-scene`, call 1 of 2)
The scene prompt is a 500-word system instruction covering five sections:
1. **The Novelist's Craft** — voice, POV, sensory immersion, emotional truth, prose rhythm, dialogue subtext, pacing, cliché eradication
2. **Continuity** — character bible enforcement, relationship score behavioural rules, consequence visibility
3. **Choice Generation** — strict Safe/Balanced/Risky slot contract, branch divergence requirement, verb-reuse ban
4. **Inventory Logic** — item persistence, inventory-gated choices, consumption clarity
5. **Image Prompt Spec** — 8-dimension cinematic visual specification for diffusion model rendering

Per-turn dynamic context injected into the human message:
- Full story history (scene + chosen action for every past turn)
- Last choice with explicit consequence instruction
- Arc guidance (Opening / Rising Action / Midpoint / Dark Night / Climax — computed from `turn / targetLength`)
- Memory block (serialised `StoryMemory` snapshot)
- Character bible block (serialised `StoryCast`)
- Established-facts guard (proper nouns + canonical choices)
- Repetition guard (opening phrases of last 5 scenes)
- Choice-wording guard (opening verbs + full text of last 3 chosen actions)
- Pacing guidance (final turn / penultimate / approaching climax / mid-story)
- Inventory guidance (item-specific drop and consumption instructions)

### Chain 3 — Memory Extraction (`/api/generate-scene`, call 2 of 2)
A focused, conservative extraction chain that reads only the *new* scene and outputs only additions: new events, new/updated characters, new locations, new secrets, gained/lost inventory. The server merges this into the existing `StoryMemory` with deterministic rules (capped at 12 events, character upsert by name, ordered location union, inventory add/remove).

### Chain 4 — Analytics (`/api/generate-analytics`)
Post-story analysis chain. Returns: story title, genre, character list, major choices, dominant emotion, hero archetype, relationship summary, inventory narrative, best/worst decision assessments, three score breakdowns (quality / complexity / creativity, 0–100), and 4–8 story DNA tags.

---

## API Endpoints

| Method | Path | Description | Key I/O |
|--------|------|-------------|---------|
| `POST` | `/api/generate-scene` | Generate next scene + memory update | In: `setup, history, lastChoice, memory, cast` → Out: `SceneOutput + StoryMemory` |
| `POST` | `/api/generate-cast` | Pre-generate full character cast | In: `setup` → Out: `StoryCast` |
| `POST` | `/api/generate-analytics` | Post-story analytics dashboard | In: `setup, history, finalScene, memory, cast` → Out: `StoryAnalyticsOutput` |
| `POST` | `/api/update-memory` | Re-extract memory without new scene | In: `setup, memory, scene, choiceMade` → Out: `{memory}` |
| `POST` | `/api/generate-title` | Generate story title (fallback) | In: `setup, history, finalScene` → Out: `{title}` |
| `GET`  | `/api/health` | Liveness probe | Out: `{status, model, provider}` |

Interactive API docs (auto-generated by FastAPI): `http://localhost:8000/docs`

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend language | Python 3.11+ |
| Web framework | FastAPI |
| AI orchestration | LangChain (LCEL chains, `ChatPromptTemplate`, `PydanticOutputParser`) |
| AI model interface | `langchain-openai` (`ChatOpenAI` with swappable `base_url`) |
| Data validation | Pydantic v2 |
| ASGI server | Uvicorn |
| Frontend | Vanilla JavaScript, HTML5, CSS3 (zero dependencies, zero build step) |
| AI image generation | Pollinations AI (free, no API key required) |
| Fonts | Google Fonts — Playfair Display, Cormorant Garamond, Inter |

---

## Running Locally

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/your-username/loom-engine-py
cd loom-engine-py
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure your AI provider

```bash
cp .env.example .env
```

Open `.env` and fill in exactly one provider block:

**IBM watsonx (recommended):**
```env
AI_BASE_URL=https://us-south.ml.cloud.ibm.com/ml/v1/text/chat?version=2024-05-01
AI_API_KEY=your_ibm_cloud_api_key
AI_MODEL=ibm/granite-3-3-8b-instruct
```

**OpenAI:**
```env
AI_BASE_URL=https://api.openai.com/v1
AI_API_KEY=sk-...
AI_MODEL=gpt-4o-mini
```

> Any OpenAI-compatible endpoint works (Ollama, Together AI, Groq, Mistral, etc.) — no code changes required.

### 3. Start the server

```bash
uvicorn main:app --reload
```

Open [http://localhost:8000](http://localhost:8000). The story engine is ready.

- **API docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health check:** [http://localhost:8000/api/health](http://localhost:8000/api/health)

---

## Features

| Feature | Description |
|---------|-------------|
| **Genre-reactive UI** | 6 genres each change the entire colour palette, particle system, and ambient lighting |
| **Cinematic scene illustrations** | AI-generated image prompt per scene, rendered via Pollinations AI with Ken Burns pan/zoom |
| **Scene typewriter reveal** | Word-by-word typewriter with correct italic span handling |
| **Progress indicator** | Scene X of Y bar with genre label |
| **Relationship sidebar** | Live character relationship scores (−5 → +5) with fill bars, updated every turn |
| **Story Memory drawer** | Collapsible panel showing objective, events, characters, locations, secrets, inventory |
| **Read Aloud** | Web Speech API narration with play/pause |
| **Story export** | Download full story + analytics as `.txt` |
| **Analytics dashboard** | SVG arc gauges, decision cards, choice chronicle timeline, relationship bars, inventory chips, DNA tags |
| **AI Insights panel** | Memory trace, relationship sparklines, inventory timeline, turning points, branching stats, AI reasoning blocks, consistency gauges, character bible |
| **Voice narration** | Browser-native speech synthesis |
| **Ambient particles** | Genre-specific particle system (motes, stars, embers, sparks) |

---

## IBM Bob & Challenge Alignment

**IBM Bob** was used throughout the full development lifecycle:
- Architecture design and iterative prompt engineering refinement
- All LangChain chain compositions (LCEL syntax, `PydanticOutputParser` schemas)
- Frontend UX design system (glassmorphism panels, animation keyframes, responsive layout)
- Analytics dashboard and AI Insights panel implementation

**Challenge theme:** *Reimagine Creative Industries — Interactive & Personalised Experiences*

Loom demonstrates that AI is not a bolt-on creative tool but a **structural creative partner** — the AI's output at each step is architecturally dependent on the reader's choices, and the story's coherence is guaranteed by the memory system, not by the model's context window.

---

## Demo Video

> 📹 [Watch the 3-minute demo](https://your-demo-link-here.com) ← replace with your link

---

## Team

| Name | University | Role |
|------|-----------|------|
| Harsh | — | Full-stack, AI engineering, prompt design |

---

## Submission Checklist

- [x] Working prototype using IBM Bob as primary development tool
- [x] Provider-agnostic: runs on IBM watsonx, OpenAI, or any compatible endpoint
- [x] Public GitHub repository with this README
- [x] `.env.example` provided — no secrets committed
- [x] Interactive API docs at `/docs`
- [x] Health endpoint at `/api/health`
- [ ] IBM SkillsBuild certificate uploaded (one per team member)
- [ ] Project page published on the challenge platform
- [ ] Demo video (≤ 3 min) recorded and linked above
