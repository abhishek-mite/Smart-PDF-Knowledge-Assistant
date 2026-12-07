import html
import subprocess
import time

import chromadb
import ollama
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="PDF Chat (RAG)",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLLECTION = "pdf_docs"
MODEL = "llama3.1:8b"  # needs about 8 GB RAM. For weak laptops use "llama3.2"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K = 6
NUM_CTX = 8192

# =====================================================================
# STYLING (UI only)
# =====================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(900px 500px at 10% -10%, rgba(124, 92, 255, 0.22), transparent 60%),
        radial-gradient(800px 500px at 95% 0%, rgba(0, 200, 255, 0.14), transparent 55%),
        #0B0F1A;
}

#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}

.block-container {
    padding-top: 2rem;
    padding-bottom: 6rem;
    max-width: 980px;
}

/* ---------- Hero ---------- */
.hero {
    padding: 34px 36px;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(124,92,255,0.25), rgba(0,200,255,0.10));
    border: 1px solid rgba(255,255,255,0.10);
    box-shadow: 0 20px 60px rgba(0,0,0,0.35);
    margin-bottom: 26px;
}
.hero h1 {
    margin: 0 0 8px 0;
    font-size: 2.3rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #ffffff, #b9a8ff 60%, #7fe3ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p {
    margin: 0;
    color: #b8c0d9;
    font-size: 1.02rem;
}
.badges {margin-top: 16px; display: flex; gap: 8px; flex-wrap: wrap;}
.badge {
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #d9ceff;
    background: rgba(124,92,255,0.16);
    border: 1px solid rgba(124,92,255,0.35);
}

/* ---------- Section titles ---------- */
.section-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
    margin: 6px 0 10px 0;
}

/* ---------- Uploader ---------- */
[data-testid="stFileUploader"] section {
    background: rgba(19, 26, 43, 0.75);
    border: 2px dashed rgba(124, 92, 255, 0.55);
    border-radius: 18px;
    padding: 26px;
    transition: all 0.2s ease;
}
[data-testid="stFileUploader"] section:hover {
    border-color: #7fe3ff;
    background: rgba(24, 33, 56, 0.9);
}

/* ---------- Buttons ---------- */
.stButton > button {
    width: 100%;
    border: none;
    border-radius: 14px;
    padding: 0.75rem 1.2rem;
    font-weight: 700;
    color: #ffffff;
    background: linear-gradient(90deg, #7C5CFF, #4DA3FF);
    box-shadow: 0 10px 28px rgba(124, 92, 255, 0.35);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 34px rgba(124, 92, 255, 0.5);
    color: #ffffff;
}

/* ---------- Status card ---------- */
.status-card {
    padding: 16px 18px;
    border-radius: 16px;
    background: rgba(19, 26, 43, 0.85);
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 12px;
}
.status-card .label {font-size: 0.72rem; color: #8f9abb; text-transform: uppercase; letter-spacing: .08em;}
.status-card .value {font-size: 1rem; font-weight: 700; color: #ffffff; word-break: break-word;}
.dot {display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:8px;}
.dot.on {background:#3ddc97; box-shadow:0 0 10px #3ddc97;}
.dot.off {background:#ff6b6b;}

.step {
    display: flex; gap: 12px; align-items: flex-start;
    padding: 10px 0; color: #c7cee6; font-size: 0.92rem;
}
.step .num {
    min-width: 26px; height: 26px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.8rem; color: #fff;
    background: linear-gradient(135deg, #7C5CFF, #4DA3FF);
}

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
    background: rgba(19, 26, 43, 0.8);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 18px;
    padding: 16px 18px;
    margin-bottom: 14px;
}
[data-testid="stChatInput"] {
    border-radius: 16px;
}

/* ---------- Source cards ---------- */
.src {
    padding: 12px 14px;
    border-radius: 12px;
    background: rgba(11, 15, 26, 0.7);
    border: 1px solid rgba(255,255,255,0.07);
    margin-bottom: 10px;
}
.src .pg {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    color: #7fe3ff;
    background: rgba(0, 200, 255, 0.12);
    border: 1px solid rgba(0, 200, 255, 0.3);
    margin-bottom: 8px;
}
.src p {margin: 0; color: #b8c0d9; font-size: 0.88rem; line-height: 1.55;}

/* ---------- Empty state ---------- */
.empty {
    text-align: center;
    padding: 40px 20px;
    border-radius: 20px;
    background: rgba(19, 26, 43, 0.6);
    border: 1px dashed rgba(255,255,255,0.12);
    color: #9aa5c7;
}
.empty .big {font-size: 2.4rem; margin-bottom: 6px;}

[data-testid="stSidebar"] {
    background: #0E1424;
    border-right: 1px solid rgba(255,255,255,0.06);
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# BACKEND (unchanged logic)
# =====================================================================
# ---------- Ollama auto setup ----------
def ollama_running():
    try:
        ollama.list()
        return True
    except Exception:
        return False


def model_installed():
    data = ollama.list()
    items = data["models"] if isinstance(data, dict) else data.models
    wanted = {MODEL, MODEL + ":latest"}
    for m in items:
        try:
            name = m["model"]
        except Exception:
            name = getattr(m, "model", "") or ""
        if name in wanted:
            return True
    return False


@st.cache_resource
def setup_ollama():
    if not ollama_running():
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return "Ollama is not installed. Install it from https://ollama.com and refresh this page."
        for _ in range(20):
            time.sleep(1)
            if ollama_running():
                break
        else:
            return "Could not start Ollama. Open the Ollama app manually and refresh this page."
    if not model_installed():
        ollama.pull(MODEL)
    return None


# ---------- Embeddings and vector database ----------
@st.cache_resource
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource
def load_db():
    return chromadb.PersistentClient(path="./chroma_db")


def chunk_text(text, size=250, overlap=50):
    words = text.split()
    step = size - overlap
    chunks = []
    for i in range(0, len(words), step):
        piece = words[i:i + size]
        if len(piece) > 15:
            chunks.append(" ".join(piece))
    return chunks


def index_pdf(file):
    reader = PdfReader(file)
    texts, metas = [], []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for chunk in chunk_text(text):
            texts.append(chunk)
            metas.append({"page": page_no})
    if not texts:
        return 0
    try:
        db.delete_collection(COLLECTION)
    except Exception:
        pass
    col = db.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    embeddings = embedder.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    ).tolist()
    col.add(
        ids=[f"chunk_{i}" for i in range(len(texts))],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )
    return len(texts)


def retrieve(question, k=TOP_K):
    col = db.get_collection(COLLECTION)
    q_emb = embedder.encode(
        [QUERY_PREFIX + question], normalize_embeddings=True
    ).tolist()
    res = col.query(query_embeddings=q_emb, n_results=min(k, col.count()))
    return res["documents"][0], res["metadatas"][0]


def chat(system, user):
    res = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        options={"temperature": 0, "num_ctx": NUM_CTX},
    )
    return res["message"]["content"].strip()


NOT_FOUND = "The answer is not available in the uploaded PDF."


def ask_llm(question, docs, metas):
    context = "\n\n".join(
        f"[Page {m['page']}]\n{d}" for d, m in zip(docs, metas)
    )

    # Pass 1: draft answer strictly from the PDF
    draft_system = (
        "You are a careful assistant. Answer the question using ONLY the "
        "PDF context provided. Do not use outside knowledge. Do not guess. "
        "Give a complete, clear and meaningful answer in correct English. "
        f"If the context does not contain the answer, reply exactly: {NOT_FOUND} "
        "Mention page numbers like (Page 3) where relevant."
    )
    draft = chat(
        draft_system,
        f"PDF context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
    )
    if NOT_FOUND in draft:
        return NOT_FOUND

    # Pass 2: verify against the PDF and fix spelling and grammar
    review_system = (
        "You are a strict editor and fact checker. You receive PDF context, "
        "a question and a draft answer. Do this: (1) remove any statement "
        "that the context does not support; (2) correct all spelling, "
        "grammar and punctuation errors; (3) make the answer clear, "
        "well structured and meaningful; (4) keep the page references. "
        "Output ONLY the final answer text, with no preface and no notes. "
        f"If nothing in the draft is supported by the context, output exactly: {NOT_FOUND}"
    )
    final = chat(
        review_system,
        f"PDF context:\n{context}\n\nQuestion: {question}\n\n"
        f"Draft answer:\n{draft}\n\nFinal answer:",
    )
    return final


# =====================================================================
# UI
# =====================================================================
st.markdown(
    f"""
<div class="hero">
    <h1>📄 PDF Chat · RAG</h1>
    <p>Upload a PDF and ask anything. Answers come only from your document, with page references.</p>
    <div class="badges">
        <span class="badge">🔒 100% Local</span>
        <span class="badge">🧠 {html.escape(MODEL)}</span>
        <span class="badge">🗄️ ChromaDB</span>
        <span class="badge">🔎 Semantic Search</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

with st.spinner(f"Preparing Ollama and model '{MODEL}' (first time can take several minutes)..."):
    setup_error = setup_ollama()

if setup_error:
    st.error(setup_error)
    st.stop()

with st.spinner("Loading embedding model..."):
    embedder = load_embedder()
    db = load_db()

# ---------- Session state ----------
if "ready" not in st.session_state:
    st.session_state["ready"] = False
if "history" not in st.session_state:
    st.session_state["history"] = []
if "filename" not in st.session_state:
    st.session_state["filename"] = None
if "chunks" not in st.session_state:
    st.session_state["chunks"] = 0


def sources_html(docs, metas):
    out = ""
    for d, m in zip(docs, metas):
        out += (
            f'<div class="src"><span class="pg">Page {m["page"]}</span>'
            f"<p>{html.escape(d)}</p></div>"
        )
    return out


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")

    if st.session_state["ready"]:
        st.markdown(
            f"""
<div class="status-card">
    <div class="label">Document</div>
    <div class="value"><span class="dot on"></span>{html.escape(st.session_state["filename"] or "")}</div>
</div>
<div class="status-card">
    <div class="label">Chunks stored</div>
    <div class="value">{st.session_state["chunks"]}</div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
<div class="status-card">
    <div class="label">Document</div>
    <div class="value"><span class="dot off"></span>No PDF processed</div>
</div>
""",
            unsafe_allow_html=True,
        )

    if st.button("🗑️ Clear chat history"):
        st.session_state["history"] = []
        st.rerun()

    st.markdown("---")
    st.markdown("### How it works")
    st.markdown(
        """
<div class="step"><div class="num">1</div><div>Upload your PDF file</div></div>
<div class="step"><div class="num">2</div><div>Click <b>Process PDF</b> to create embeddings</div></div>
<div class="step"><div class="num">3</div><div>Ask questions in the chat box</div></div>
<div class="step"><div class="num">4</div><div>Check the sources under each answer</div></div>
""",
        unsafe_allow_html=True,
    )

# ---------- Upload section ----------
st.markdown('<div class="section-title">1 · Upload your document</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Upload a PDF", type="pdf", label_visibility="collapsed"
)

if uploaded:
    if st.button("⚡ Process PDF"):
        with st.spinner("Reading PDF and creating embeddings..."):
            n = index_pdf(uploaded)
        if n == 0:
            st.error("No text found. This may be a scanned PDF (needs OCR).")
        else:
            st.session_state["ready"] = True
            st.session_state["filename"] = uploaded.name
            st.session_state["chunks"] = n
            st.session_state["history"] = []
            st.success(f"Done! Stored {n} chunks in the vector database.")

# ---------- Chat section ----------
st.markdown('<div class="section-title">2 · Ask questions</div>', unsafe_allow_html=True)

if not st.session_state["ready"]:
    st.markdown(
        """
<div class="empty">
    <div class="big">💬</div>
    <b>Your conversation will appear here</b><br>
    Upload a PDF and click <b>Process PDF</b> to get started.
</div>
""",
        unsafe_allow_html=True,
    )
else:
    for item in st.session_state["history"]:
        with st.chat_message("user", avatar="🧑"):
            st.markdown(item["q"])
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(item["a"])
            with st.expander("📚 Source passages used"):
                st.markdown(item["sources"], unsafe_allow_html=True)

    question = st.chat_input("Ask anything about your PDF...")
    if question:
        with st.chat_message("user", avatar="🧑"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            try:
                with st.spinner("Searching, answering and checking (may take a minute)..."):
                    docs, metas = retrieve(question)
                    answer = ask_llm(question, docs, metas)
                st.markdown(answer)
                src = sources_html(docs, metas)
                with st.expander("📚 Source passages used"):
                    st.markdown(src, unsafe_allow_html=True)
                st.session_state["history"].append(
                    {"q": question, "a": answer, "sources": src}
                )
            except Exception as e:
                st.error(f"Error: {e}")