import json
import os
import io
import time
from search import search, get_document_chunks
from gtts import gTTS
from dotenv import load_dotenv
from openai import OpenAI
import sys
from pathlib import Path

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
from memory import load_memory, save_memory
from search import search

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "openai/gpt-oss-20b"
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.60"))

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search uploaded PDFs and notes.txt in Qdrant for factual answers from the user's documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_user_memory",
            "description": "Save an important personal fact or preference the user shares (e.g., name, role, goal).",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "Short fact to remember"}
                },
                "required": ["fact"],
            },
        },
    },
]


def answer(question: str) -> str:
    hits = [(s, c) for s, c in search(question, k=4) if s >= MIN_SCORE]
    if not hits:
        return "I don't know based on the documents."

    context = "\n\n".join(f"[{i+1}] {chunk}" for i, (_, chunk) in enumerate(hits))
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": "Answer strictly using the numbered context. Cite sources like [1], [2]. If not in context, say you don't know.",
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content


def chat(messages: list[dict]) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.7,
        messages=[{"role": "system", "content": "You are a helpful, concise assistant."}] + messages,
    )
    return resp.choices[0].message.content


def agent_reply(question: str, history: list[dict]) -> str:
    user_mem = load_memory()
    system_prompt = (
        "You are an Agentic RAG assistant. "
        "Use `search_knowledge_base` whenever the user asks about documents, notes, PDFs, or specific facts. "
        "If `search_knowledge_base` returns no matches above the 0.60 threshold, tell the user you don't know based on their documents—do not guess. "
        "Use `save_user_memory` when the user shares personal info (name, skills, goals) to remember."
    )
    if user_mem:
        system_prompt += f"\n\nKnown user memory:\n{user_mem}"

    msgs = [{"role": "system", "content": system_prompt}] + history[-6:] + [{"role": "user", "content": question}]

    first_resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        messages=msgs,
        tools=TOOLS,
        tool_choice="auto",
    )
    assistant_msg = first_resp.choices[0].message

    if not assistant_msg.tool_calls:
        return assistant_msg.content

    msgs.append(assistant_msg)
    for call in assistant_msg.tool_calls:
        args = json.loads(call.function.arguments)
        if call.function.name == "search_knowledge_base":
            hits = [(s, c) for s, c in search(args["query"], k=4) if s >= MIN_SCORE]
            tool_out = (
                "\n\n".join(f"[{i+1}] {chunk}" for i, (_, chunk) in enumerate(hits))
                if hits
                else f"No matching chunks found (threshold {MIN_SCORE})."
            )
        elif call.function.name == "save_user_memory":
            save_memory(args["fact"])
            tool_out = "Saved to user memory."
        else:
            tool_out = "Unknown tool."

        msgs.append({"role": "tool", "tool_call_id": call.id, "content": tool_out})

    final_resp = client.chat.completions.create(model=MODEL, temperature=0.2, messages=msgs)
    return final_resp.choices[0].message.content

def transcribe_audio(audio_file, language: str = "en") -> str:
    kwargs = {
        "file": ("voice.wav", audio_file.getvalue()),
        "model": "whisper-large-v3-turbo",
    }
    if language != "auto":
        kwargs["language"] = language
    if language == "en":
        kwargs["prompt"] = "Technical terms: RAG, Qdrant, Groq, Streamlit, FastEmbed, Python, AIML."

    transcription = client.audio.transcriptions.create(**kwargs)
    return transcription.text.strip()


def make_spoken_summary(answer_text: str, language: str = "en") -> str:
    lang_hint = {"en": "English", "te": "Telugu", "hi": "Hindi"}.get(language, "English")
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.3,
        max_tokens=700,
        messages=[
            {
                "role": "system",
                "content": (
                    f"Give a complete, crisp 2 to 3 sentence spoken overview in {lang_hint} (under 60 words). "
                    "Always finish your last sentence completely. "
                    "No markdown, no bullets, no URLs, and no [1] citations."
                ),
            },
            {"role": "user", "content": answer_text[:1500]},
        ],
    )
    return resp.choices[0].message.content.strip()

def text_to_speech(text: str, language: str = "en") -> bytes:
    tts_lang = "en" if language == "auto" else language
    tts = gTTS(text=text, lang=tts_lang, tld="co.in" if tts_lang == "en" else "com", slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    return buf.getvalue()

def _format_sources(hits: list[tuple[float, str]]) -> list[dict]:
    parsed = []
    for score, chunk in hits:
        if chunk.startswith("[") and "]" in chunk:
            src, body = chunk[1:].split("]", 1)
            parsed.append({"source": src.strip(), "score": round(float(score), 3), "text": body.strip()})
        else:
            parsed.append({"source": "document", "score": round(float(score), 3), "text": chunk.strip()})
    return parsed


def answer_with_trace(question: str) -> dict:
    t0 = time.perf_counter()
    raw_hits = search(question, k=4)
    hits = [(s, c) for s, c in raw_hits if s >= MIN_SCORE]
    sources = _format_sources(hits)

    trace = [
        f"1. User Query: {question}",
        "2. Agent Decision: Strict Document RAG (forced retrieval)",
        "3. Tool Selection: search_knowledge_base",
        f"4. Qdrant Retrieval: {len(hits)}/{len(raw_hits)} chunks passed MIN_SCORE >= {MIN_SCORE}",
    ]

    if not hits:
        latency = round(time.perf_counter() - t0, 2)
        reply = "I don't know based on the documents."
        trace.append(f"5. Final Response: Abstained to prevent hallucination ({latency}s)")
        return {"reply": reply, "sources": [], "trace": trace, "abstained": True, "latency": latency, "avg_score": 0.0}

    context = "\n\n".join(f"[{i+1}] {c}" for i, (_, c) in enumerate(hits))
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Answer strictly using the numbered context. Cite sources like [1], [2]."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    latency = round(time.perf_counter() - t0, 2)
    avg_score = round(sum(s for s, _ in hits) / len(hits), 3)
    trace.append(f"5. Final Response: Generated grounded answer ({latency}s)")
    return {"reply": resp.choices[0].message.content, "sources": sources, "trace": trace, "abstained": False, "latency": latency, "avg_score": avg_score}


def agent_with_trace(question: str, history: list[dict], active_files: list[str] | None = None) -> dict:
    t0 = time.perf_counter()
    trace = [f"1. User Query: {question}"]

    # Case A: User just attached a file OR asked to summarize -> read chunks directly from that file
    is_summary = any(w in question.lower() for w in ["summarize", "summary", "key points", "overview", "topics"])
    if active_files or is_summary:
        target = active_files[-1] if active_files else None
        hits = get_document_chunks(target, limit=8)
        sources = _format_sources(hits)
        trace.extend([
            f"2. Agent Decision: Direct document read ({target or 'latest docs'})",
            "3. Tool Selection: get_document_chunks",
            f"4. Qdrant Retrieval: Loaded {len(hits)} chunks",
        ])
        if not hits:
            latency = round(time.perf_counter() - t0, 2)
            trace.append(f"5. Final Response: No document chunks found ({latency}s)")
            return {"reply": "No documents found in the knowledge base yet.", "sources": [], "trace": trace, "abstained": True, "latency": latency, "avg_score": 0.0}

        context = "\n\n".join(f"[{i+1}] {c}" for i, (_, c) in enumerate(hits))
        resp = client.chat.completions.create(
            model=MODEL,
            temperature=0.2,
            messages=[
                {"role": "system", "content": "Answer clearly using only the provided document chunks. Cite sources like [1], [2]."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )
        latency = round(time.perf_counter() - t0, 2)
        trace.append(f"5. Final Response: Generated summary/answer ({latency}s)")
        return {"reply": resp.choices[0].message.content, "sources": sources, "trace": trace, "abstained": False, "latency": latency, "avg_score": 1.0}

    # Case B: Normal Agentic routing via Groq tool calling
    user_mem = load_memory()
    system_prompt = (
        "You are an Agentic RAG assistant. "
        "Use `search_knowledge_base` whenever the user asks about documents, notes, PDFs, or specific facts. "
        "Use `save_user_memory` when the user shares personal info to remember."
    )
    if user_mem:
        system_prompt += f"\n\nKnown user memory:\n{user_mem}"

    msgs = [{"role": "system", "content": system_prompt}] + history[-6:] + [{"role": "user", "content": question}]
    first_resp = client.chat.completions.create(
        model=MODEL, temperature=0.2, messages=msgs, tools=TOOLS, tool_choice="auto"
    )
    assistant_msg = first_resp.choices[0].message

    if not assistant_msg.tool_calls:
        latency = round(time.perf_counter() - t0, 2)
        trace.extend([
            "2. Agent Decision: Direct answer (no search needed)",
            "3. Tool Selection: None",
            "4. Qdrant Retrieval: Skipped",
            f"5. Final Response: Answered directly ({latency}s)",
        ])
        return {"reply": assistant_msg.content, "sources": [], "trace": trace, "abstained": False, "latency": latency, "avg_score": None}

    call = assistant_msg.tool_calls[0]
    args = json.loads(call.function.arguments)

    if call.function.name == "save_user_memory":
        save_memory(args["fact"])
        latency = round(time.perf_counter() - t0, 2)
        trace.extend(["2. Agent Decision: Memory update", "3. Tool Selection: save_user_memory", "4. Qdrant Retrieval: Skipped", f"5. Final Response: Saved memory ({latency}s)"])
        return {"reply": f"Got it! I'll remember: {args['fact']}", "sources": [], "trace": trace, "abstained": False, "latency": latency, "avg_score": None}

    # search_knowledge_base (clean second call without tool_calls history so Groq never throws 400)
    raw_hits = search(args["query"], k=4)
    hits = [(s, c) for s, c in raw_hits if s >= MIN_SCORE]
    sources = _format_sources(hits)
    trace.extend([
        "2. Agent Decision: Document lookup required",
        f"3. Tool Selection: search_knowledge_base(query='{args['query']}')",
        f"4. Qdrant Retrieval: {len(hits)}/{len(raw_hits)} chunks passed MIN_SCORE >= {MIN_SCORE}",
    ])

    if not hits:
        latency = round(time.perf_counter() - t0, 2)
        trace.append(f"5. Final Response: Abstained to prevent hallucination ({latency}s)")
        return {"reply": "I don't know based on the documents.", "sources": [], "trace": trace, "abstained": True, "latency": latency, "avg_score": 0.0}

    context = "\n\n".join(f"[{i+1}] {c}" for i, (_, c) in enumerate(hits))
    final_resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Answer strictly using the numbered context. Cite sources like [1], [2]."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    latency = round(time.perf_counter() - t0, 2)
    avg_score = round(sum(s for s, _ in hits) / len(hits), 3)
    trace.append(f"5. Final Response: Generated grounded answer ({latency}s)")
    return {"reply": final_resp.choices[0].message.content, "sources": sources, "trace": trace, "abstained": False, "latency": latency, "avg_score": avg_score}