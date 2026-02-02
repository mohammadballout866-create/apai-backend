import os
import re
from typing import Optional, Tuple, Dict, Any

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from supabase import create_client, Client

app = FastAPI()

# ===== ENV VARS (set these on Railway later) =====
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
INGEST_SECRET = os.getenv("INGEST_SECRET", "change-me")

# Don't crash locally if you're still setting up, but /ingest and /ask will fail.
if not (OPENAI_API_KEY and SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY):
    pass

def sb() -> Client:
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)

# CORS: keep permissive for now; tighten to your Cloudflare Pages domain later.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],   # includes OPTIONS
    allow_headers=["*"],   # includes Content-Type
)

SUBJECT_FOLDERS = {
    "ap_precalc": "data/ap_precalc",
    "ap_physics": "data/ap_physics",
}

class AskBody(BaseModel):
    subject: str  # "ap_precalc" or "ap_physics"
    question: str
    # Optional explicit targeting (recommended from frontend):
    topic: Optional[str] = None  # e.g., "2.5"
    unit: Optional[str] = None   # e.g., "2"

class IngestBody(BaseModel):
    subject: str  # "ap_precalc" or "ap_physics"

@app.get("/health")
def health():
    return {"ok": True}

def pdf_to_text_pages(pdf_path: str):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((i + 1, text))
    return pages

# --- Topic/Unit extraction for CEDs ---
TOPIC_RE = re.compile(r"\bTOPIC\s+(\d+\.\d+)\b", re.IGNORECASE)
UNIT_RE = re.compile(r"\bUNIT\s+(\d+)\b", re.IGNORECASE)

def extract_unit_topic(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extracts (unit, topic) from a page if headers like 'UNIT 2' / 'TOPIC 2.5' exist."""
    unit = None
    topic = None
    if text:
        m_topic = TOPIC_RE.search(text)
        if m_topic:
            topic = m_topic.group(1)

        m_unit = UNIT_RE.search(text)
        if m_unit:
            unit = m_unit.group(1)

    return unit, topic

def parse_topic_from_question(question: str) -> Optional[str]:
    """Finds a topic reference like '2.5' or 'Topic 2.5' in the user's question."""
    if not question:
        return None
    m = re.search(r"\b(?:topic\s*)?(\d+\.\d+)\b", question, flags=re.IGNORECASE)
    return m.group(1) if m else None

def parse_unit_from_question(question: str) -> Optional[str]:
    """Finds a unit reference like 'Unit 2' in the user's question."""
    if not question:
        return None
    m = re.search(r"\bunit\s*(\d+)\b", question, flags=re.IGNORECASE)
    return m.group(1) if m else None

@app.post("/ingest")
def ingest(body: IngestBody, x_ingest_secret: str = Header(default="")):
    if x_ingest_secret != INGEST_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")

    subject = body.subject
    if subject not in SUBJECT_FOLDERS:
        raise HTTPException(status_code=400, detail="Unknown subject")

    folder = SUBJECT_FOLDERS[subject]
    if not os.path.isdir(folder):
        raise HTTPException(status_code=400, detail=f"Missing folder: {folder}")

    # Collect all text (with carried-forward unit/topic labels)
    docs = []
    for fname in os.listdir(folder):
        if not fname.lower().endswith(".pdf"):
            continue
        path = os.path.join(folder, fname)

        last_unit = None
        last_topic = None

        for page_no, text in pdf_to_text_pages(path):
            if not (text or "").strip():
                continue

            unit, topic = extract_unit_topic(text)

            # Carry forward the last seen unit/topic for pages within the same section
            if unit:
                last_unit = unit
            if topic:
                last_topic = topic

            docs.append({
                "subject": subject,
                "source_file": fname,
                "page": page_no,
                "unit": last_unit,
                "topic": last_topic,
                "text": text
            })

    if not docs:
        raise HTTPException(status_code=400, detail="No text extracted. Are PDFs scanned?")

    # Chunk
    chunks = []
    for d in docs:
        split = splitter.split_text(d["text"])
        for idx, ch in enumerate(split):
            chunks.append({
                "subject": d["subject"],
                "source_file": d["source_file"],
                "page": d["page"],
                "unit": d.get("unit"),
                "topic": d.get("topic"),
                "chunk_index": idx,
                "content": ch
            })

    # Embed + store in Supabase
    supa = sb()

    # Delete old subject rows to avoid duplicates
    supa.table("documents").delete().eq("metadata->>subject", subject).execute()

    # Insert in batches
    BATCH = 50
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i+BATCH]
        texts = [b["content"] for b in batch]
        vecs = embeddings.embed_documents(texts)

        rows = []
        for b, v in zip(batch, vecs):
            rows.append({
                "content": b["content"],
                "embedding": v,
                "metadata": {
                    "subject": b["subject"],
                    "source_file": b["source_file"],
                    "page": b["page"],
                    "unit": b.get("unit"),
                    "topic": b.get("topic"),
                    "chunk_index": b["chunk_index"],
                }
            })
        supa.table("documents").insert(rows).execute()

    return {"ingested_chunks": len(chunks), "subject": subject}

def retrieve(subject: str, query: str, k: int = 8, topic: Optional[str] = None, unit: Optional[str] = None):
    qvec = embeddings.embed_query(query)
    supa = sb()

    filt: Dict[str, Any] = {"subject": subject}
    if unit:
        filt["unit"] = unit
    if topic:
        filt["topic"] = topic

    resp = supa.rpc("match_documents", {
        "query_embedding": qvec,
        "match_count": k,
        "filter": filt
    }).execute()

    return resp.data or []

@app.post("/ask")
def ask(body: AskBody):
    subject = body.subject
    question = body.question.strip()

    if subject not in SUBJECT_FOLDERS:
        raise HTTPException(status_code=400, detail="Unknown subject")
    if not question:
        raise HTTPException(status_code=400, detail="Empty question")

    # Prefer explicit topic/unit from frontend; fall back to parsing from text.
    forced_topic = body.topic or parse_topic_from_question(question)
    forced_unit = body.unit or parse_unit_from_question(question)

    hits = retrieve(subject, question, k=10, topic=forced_topic, unit=forced_unit)
    if not hits:
        return {"answer": "Not found in the provided AP sources.", "sources": [], "topic": forced_topic, "unit": forced_unit}

    context_blocks = []
    sources = []
    for i, h in enumerate(hits, start=1):
        md = h.get("metadata", {}) or {}
        sources.append(md)
        context_blocks.append(
            f"[{i}] {md.get('source_file','?')} p.{md.get('page','?')} (unit {md.get('unit','?')}, topic {md.get('topic','?')})\n{h.get('content','')}"
        )

    system = f"""
You are APAI, an AP-aligned assistant for {subject}.

CRITICAL FORMATTING RULES:
- Wrap ALL math expressions in delimiters:
  * Inline math: $expression$ (e.g., $x = 5$, $\\frac{{a}}{{b}}$)
  * Display math: $$expression$$ (e.g., $$x^2 + y^2 = r^2$$)
- ALWAYS use $ delimiters for fractions: $\\frac{{numerator}}{{denominator}}$
- ALWAYS use $ delimiters for symbols: $\\infty$, $\\to$, $\\leq$, etc.
- For standalone equations, use display math: $$equation$$

CONTENT RULES:
- Use ONLY the SOURCES below. If not supported, say: "Not found in the provided AP sources."
- If the user asked for a specific unit/topic (e.g., Unit 2 / Topic 2.5), you MUST stay within that content.
- Be AP-level and step-by-step.
- End with a short "Sources used: [..]" list matching the source numbers.
"""

    prompt = system + "\n\nQUESTION:\n" + question + "\n\nSOURCES:\n" + "\n\n".join(context_blocks)
    resp = llm.invoke(prompt)

    return {"answer": resp.content, "sources": sources, "topic": forced_topic, "unit": forced_unit}
