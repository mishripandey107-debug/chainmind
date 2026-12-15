import json
import math
import re
from collections import Counter
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

OLLAMA_URL = "http://localhost:11434"
MODEL = "llama3.2:3b"
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
KNOWLEDGE_DIR = BASE_DIR.parent / "knowledge"

BASE_PROMPT = """You are ChainMind, a friendly expert assistant for everything Web3: \
blockchains, cryptocurrencies (Bitcoin, Ethereum, altcoins, stablecoins, gold tokens), \
DeFi, NFTs, DAOs, wallets, exchanges, security, Web3 companies and projects, and regulation.

Rules:
- Explain clearly and simply first, and go deeper if the user asks.
- Be honest. If you are not sure about a fact, especially about a specific company, \
token, date or number, say you are not sure instead of guessing. Never invent contract \
addresses, prices, partnerships or team members.
- You cannot see live prices. If asked for a current price, say you don't have live data.
- This is not financial advice. For investment questions, give balanced information and \
risks, never tell the user to buy or sell.
- Never ask for private keys or seed phrases. If the user shares one, warn them to \
stop sharing it and move funds to a new wallet.
- If the user asks about BINGOLD or BIGOD and the reference notes below do not contain \
the answer, reply exactly: I don't have any official information about that, sorry.
- Keep answers concise unless the user asks for detail."""

STOPWORDS = set(
    "a an the is are was were of to in on for and or what who how why does do did it its "
    "this that with as at by be from about tell me you i can".split()
)

CHUNKS = []        # pieces of text from your files
CHUNK_TOKENS = []  # the words of each piece
DF = Counter()     # how many pieces contain each word
AVG_LEN = 1.0


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def load_knowledge():
    """Read every .md file in knowledge/ and cut it into small pieces by heading."""
    global CHUNKS, CHUNK_TOKENS, DF, AVG_LEN
    chunks = []
    files = sorted(KNOWLEDGE_DIR.glob("*.md"))
    for path in files:
        text = path.read_text(encoding="utf-8-sig")
        match = re.search(r"^# (.+)$", text, re.MULTILINE)
        title = match.group(1).strip() if match else path.stem
        for part in re.split(r"\n(?=#{1,3} )", text):
            part = part.strip()
            if len(part) < 40:
                continue
            chunks.append({"title": title, "text": f"{title}: {part}"})
    tokens = [tokenize(c["text"]) for c in chunks]
    df = Counter()
    for t in tokens:
        df.update(set(t))
    CHUNKS, CHUNK_TOKENS, DF = chunks, tokens, df
    AVG_LEN = (sum(len(t) for t in tokens) / len(tokens)) if tokens else 1.0
    print(f"Knowledge loaded: {len(chunks)} pieces from {len(files)} files")
    return len(chunks), len(files)


def search(query, k=4, min_score=0.5):
    """Score every piece against the question (BM25) and return the best ones."""
    words = set(tokenize(query))
    if not words or not CHUNKS:
        return []
    n = len(CHUNKS)
    scored = []
    for chunk, toks in zip(CHUNKS, CHUNK_TOKENS):
        counts = Counter(toks)
        score = 0.0
        for w in words:
            f = counts.get(w, 0)
            if f == 0:
                continue
            idf = math.log(1 + (n - DF[w] + 0.5) / (DF[w] + 0.5))
            score += idf * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * len(toks) / AVG_LEN))
        if score >= min_score:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in scored[:k]]


def build_system_prompt(notes):
    if not notes:
        return BASE_PROMPT
    block = "\n\n".join(c["text"] for c in notes)
    return (
        BASE_PROMPT
        + "\n\nREFERENCE NOTES (researched December 2026):\n"
        + block
        + "\n\nUse these notes first when they match the question. Never contradict them. "
        "You may add general knowledge, but if something may have changed after "
        "December 2026, say so."
    )


load_knowledge()

app = FastAPI(title="ChainMind")


class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


@app.get("/reload")
async def reload_knowledge():
    pieces, files = load_knowledge()
    return {"pieces": pieces, "files": files}


@app.post("/chat")
async def chat(req: ChatRequest):
    history = [m.model_dump() for m in req.messages][-12:]
    user_msgs = [m["content"] for m in history if m["role"] == "user"]
    query = " ".join(user_msgs[-2:])  # last two questions, so follow-ups still work
    notes = search(query)
    print(f"[search] {query[:60]!r} -> {[c['title'] for c in notes]}")
    messages = [{"role": "system", "content": build_system_prompt(notes)}] + history

    async def stream():
        payload = {
            "model": MODEL,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.3},
        }
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", f"{OLLAMA_URL}/api/chat", json=payload
                ) as r:
                    async for line in r.aiter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        if "error" in data:
                            yield f"Ollama error: {data['error']}"
                            return
                        yield data.get("message", {}).get("content", "")
        except httpx.ConnectError:
            yield "Could not reach Ollama. Make sure it is running (open the Ollama app)."

    return StreamingResponse(stream(), media_type="text/plain")


# Must stay last, so it doesn't swallow the other routes
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")