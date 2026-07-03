# -*- coding: utf-8 -*-
"""
Lam Pao Dam Q&A Dashboard (styled: white / light-blue / yellow)
- ผู้ใช้ทั่วไป: กรอก Anthropic API Key ของตัวเอง -> ถามคำถาม (RAG two-pass -> claude-sonnet-4-6)
- นักพัฒนา: ปลดล็อกด้วยรหัส (Secrets: DEV_PASSCODE) -> เพิ่มเอกสาร -> rebuild index -> ดาวน์โหลดไป commit
"""

import os
import time
import json
import base64
import pickle
import tempfile
import urllib.request
import urllib.error
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import anthropic

st.set_page_config(page_title="Lam Pao Dam Q&A", page_icon="💧", layout="wide")

MODEL_NAME_DEFAULT = "claude-sonnet-4-6"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# ==================================================================
# ธีม / CSS  (ขาว / ฟ้าอ่อน / เหลือง, ฟอนต์ Sarabun)
# ==================================================================
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@400;500;600;700&display=swap');

    :root{
        --blue-900:#123A5A; --blue-700:#1F6091; --blue-500:#2C7BB6;
        --blue-100:#EAF6FF; --blue-050:#F5FBFF;
        --yellow:#F6C445; --yellow-soft:#FFF3CC;
        --ink:#1B2A3A; --muted:#5B7186;
    }
    html, body, [class*="css"], .stApp, textarea, input, button, select{
        font-family:'Sarabun','Segoe UI',sans-serif !important;
    }
    .stApp{ background:var(--blue-050); }

    /* แบนเนอร์หัวเพจ */
    .hero{
        position:relative; border-radius:18px; overflow:hidden;
        background:linear-gradient(135deg,#EAF6FF 0%,#D3EDFB 55%,#BEE3F7 100%);
        padding:26px 30px 46px 30px; margin-bottom:8px;
        box-shadow:0 6px 22px rgba(31,96,145,.12);
        border:1px solid #CFE8F7;
    }
    .hero h1{
        font-size:2.15rem; font-weight:700; color:var(--blue-900);
        margin:0 0 6px 0; line-height:1.2;
    }
    .hero p{ font-size:1.02rem; color:var(--blue-700); margin:0; max-width:760px; }
    .hero .accent{
        display:inline-block; height:5px; width:74px; border-radius:4px;
        background:var(--yellow); margin-bottom:14px;
    }
    .hero .wave{ position:absolute; left:0; right:0; bottom:-2px; width:100%; display:block; }
    .hero .badge{
        display:inline-block; background:var(--yellow-soft); color:#8A6D00;
        border:1px solid #F0DFA0; padding:3px 12px; border-radius:999px;
        font-size:.82rem; font-weight:600; margin-top:12px;
    }

    /* ปุ่ม */
    .stButton > button{
        border-radius:10px; font-weight:600; border:1px solid #CFE3F2;
        transition:all .15s ease;
    }
    .stButton > button:hover{ transform:translateY(-1px); box-shadow:0 4px 12px rgba(44,123,182,.18); }
    .stButton > button[kind="primary"]{
        background:var(--blue-500); border:none; color:#fff;
    }
    .stButton > button[kind="primary"]:hover{ background:var(--blue-700); }

    /* การ์ด metric */
    [data-testid="stMetric"]{
        background:#fff; border:1px solid #DCEBF7; border-radius:14px;
        padding:14px 16px; box-shadow:0 2px 10px rgba(31,96,145,.06);
    }
    [data-testid="stMetricValue"]{ color:var(--blue-700); font-weight:700; }

    /* กล่องคำตอบ (st.success) */
    [data-testid="stNotification"]{ border-radius:14px; }

    /* Sidebar */
    [data-testid="stSidebar"]{
        background:linear-gradient(180deg,#FFFFFF 0%,#F2FAFF 100%);
        border-right:1px solid #E1EFF9;
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h1{ color:var(--blue-900); }

    /* หัวข้อทั่วไป */
    h1,h2,h3{ color:var(--blue-900); }
    .stExpander{ border:1px solid #E1EFF9 !important; border-radius:12px !important; }
    textarea{ border-radius:10px !important; }
   /* ช่องกรอกข้อความ / API Key */
    [data-testid="stSidebar"] input{
        background:#FFFDF2 !important;          /* พื้นเหลืองอ่อน */
        border:1.5px solid #7FB6DE !important;   /* ขอบฟ้า */
        border-radius:10px !important;
        color:var(--ink) !important;
    }
    [data-testid="stSidebar"] input:focus{
        border-color:var(--blue-500) !important;
        box-shadow:0 0 0 3px rgba(44,123,182,.18) !important;
    }
    /* กล่องครอบ input (password มีปุ่มตา) */
    [data-testid="stSidebar"] [data-baseweb="input"]{
        background:#FFFDF2 !important;
        border-radius:10px !important;
    }
    </style>
    """, unsafe_allow_html=True)


def render_header():
    st.markdown("""
    <div class="hero">
        <span class="accent"></span>
        <h1>                    Lam Pao Dam Question and Answer System</h1>
        <p>Lam Pao Dam Q&A: Answers are based on actual corpus research, documents, and publications, 
        with all sources cited for accuracy and traceability.</p>
        <span class="badge"> Claude · claude-sonnet-4-6</span>
        <svg class="wave" viewBox="0 0 1440 60" preserveAspectRatio="none" height="46"
             xmlns="http://www.w3.org/2000/svg">
            <path fill="#F5FBFF" d="M0,32 C240,64 480,0 720,20 C960,40 1200,64 1440,28 L1440,60 L0,60 Z"/>
            <path fill="#2C7BB6" opacity="0.10" d="M0,40 C240,10 480,60 720,42 C960,24 1200,8 1440,44 L1440,60 L0,60 Z"/>
        </svg>
    </div>
    """, unsafe_allow_html=True)


SYS_PROMPTS = {
    "th": {
        "strict": (
            "คุณคือระบบตอบคำถามอัจฉริยะที่ทำหน้าที่ดึงข้อมูลจากเอกสารอ้างอิง\n"
            "ข้อบังคับเด็ดขาด:\n"
            "1. จงตอบคำถามโดยอ้างอิงจากข้อเท็จจริงใน 'บริบทข้อมูล' ที่กำหนดให้แบบ 100% เท่านั้น\n"
            "2. ห้ามใช้ความรู้เดิม ห้ามสุ่มเดาตัวเลข หรือใส่ความคิดเห็นเพิ่มเข้าไปเด็ดขาด\n"
            "3. หากในบริบทข้อมูลไม่มีคำตอบระบุอยู่เลย ให้ตอบว่า 'ไม่พบข้อมูลในเอกสารอ้างอิง' เท่านั้น"
        ),
        "hybrid": (
            "คุณคือวิศวกรผู้เชี่ยวชาญด้านข้อมูลเทคนิคของเขื่อนลำปาว\n"
            "ข้อบังคับเด็ดขาดในการตอบรอบแก้มือ:\n"
            "1. จงตอบคำถามโดยอ้างอิงจากข้อเท็จจริงใน 'บริบทข้อมูลขยายขอบเขต' เป็นหลักคิดเป็น 70%\n"
            "2. อีก 30% ให้ใช้ทักษะการเรียบเรียง การวิเคราะห์ และเชื่อมโยงตัวเลขที่มีอยู่จริงในเนื้อหามาสรุปให้สมบูรณ์\n"
            "3. ห้ามสุ่มเดาชื่อชนิดเขื่อน ห้ามสุ่มเดาตัวเลขสถิติใหม่ หรือนำข้อมูลเขื่อนอื่นมาตอบเด็ดขาด "
            "(หากข้อมูลไม่ระบุ ให้เขียนว่าไม่มีข้อมูลในเอกสาร ไม่ต้องเดาให้)"
        ),
        "not_found": "ไม่พบข้อมูล",
    },
    "en": {
        "strict": (
            "You are an intelligent question-answering system whose job is to retrieve information from reference documents.\n"
            "Absolute rules:\n"
            "1. Answer the question based 100% ONLY on the facts in the provided 'CONTEXT'.\n"
            "2. Do NOT use prior knowledge, do NOT guess any numbers, and do NOT add any extra opinions.\n"
            "3. If the context contains no answer at all, respond ONLY with: 'No information found in the reference documents'.\n"
            "4. Always respond in English."
        ),
        "hybrid": (
            "You are an engineer specializing in the technical data of Lam Pao Dam.\n"
            "Absolute rules for this second-pass answer:\n"
            "1. Base your answer primarily (70%) on the facts in the 'EXPANDED CONTEXT'.\n"
            "2. For the remaining 30%, use your composition, analysis, and reasoning skills to connect the real "
            "numbers present in the content into a complete summary.\n"
            "3. Do NOT guess the dam type, do NOT invent new statistics, and do NOT bring in data from other dams. "
            "(If not specified, state that the information is not in the documents -- do not guess.)\n"
            "4. Always respond in English."
        ),
        "not_found": "No information found",
    },
}

# ------------------------------------------------------------------
# ตรวจสอบ API Key + เครดิต
# ------------------------------------------------------------------
def verify_api_key(api_key, model):
    try:
        client = anthropic.Anthropic(api_key=api_key)
        client.messages.create(model=model, max_tokens=1,
                               messages=[{"role": "user", "content": "ping"}])
        return True, "API Key It's working and I have enough credit."
    except anthropic.AuthenticationError:
        return False, "API Key Invalid or cancelled. Please check the key again."
    except anthropic.PermissionError:
        return False, "API Key This does not have access to the selected model."
    except anthropic.BadRequestError as e:
        msg = str(e).lower()
        if any(w in msg for w in ("credit", "balance", "billing")):
            return False, ("Insufficient credit in the account. (credit balance too low) — "
                           "Please go to top up your credits at console.anthropic.com > Billing ก่อนใช้งาน")
        return False, f"The request is invalid.: {e}"
    except anthropic.RateLimitError:
        return False, "Your call rate has been temporarily restricted. Please try again later."
    except Exception as e:
        return False, f"Key verification failed.: {e}"


@st.cache_resource(show_spinner="Loading model. embedding ...")
def load_embedding_model():
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@st.cache_resource(show_spinner="Loading the RAG index. ...")
def load_resources():
    df_chunks = pd.read_csv("processed_chunks.csv", encoding="utf-8")
    corpus = df_chunks["content"].astype(str).tolist()
    index = faiss.read_index("faiss_index.index")
    with open("bm25_engine.pkl", "rb") as f:
        bm25 = pickle.load(f)
    return corpus, index, bm25


def get_active_resources(embedding_model):
    if st.session_state.get("rebuilt"):
        return st.session_state["rebuilt"]
    return load_resources()


def retrieve(question, corpus, embedding_model, index, bm25, k):
    q_embedding = embedding_model.encode([question]).astype("float32")
    _, faiss_indices = index.search(q_embedding, k)
    tokenized_query = question.split(" ")
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_top = list(np.argsort(bm25_scores)[-k:])
    combined = list(set(list(faiss_indices[0]) + bm25_top))
    sources, context_text = [], ""
    for c_idx in combined:
        if 0 <= c_idx < len(corpus):
            context_text += corpus[c_idx] + "\n\n"
            sources.append({
                "chunk_id": int(c_idx),
                "in_faiss": c_idx in faiss_indices[0],
                "bm25_score": float(bm25_scores[c_idx]),
                "text": corpus[c_idx],
            })
    return context_text, sources


def ask_claude(client, model, system_prompt, user_message, temperature, max_tokens):
    resp = client.messages.create(
        model=model, max_tokens=max_tokens, system=system_prompt,
        messages=[{"role": "user", "content": user_message}], temperature=temperature,
    )
    return resp.content[0].text.strip()


# ------------------------------------------------------------------
# ฟังก์ชันโหมดนักพัฒนา
# ------------------------------------------------------------------
def fetch_url_text(url, max_chars_per_doc=200000):
    """ดึงเนื้อหาจาก URL (รองรับหน้าเว็บ HTML และไฟล์ PDF) คืนข้อความล้วน"""
    import io
    import requests
    headers = {"User-Agent": "Mozilla/5.0 (LamPaoDashboard; research use)"}
    r = requests.get(url.strip(), headers=headers, timeout=30)
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "").lower()
    if "pdf" in ctype or url.lower().split("?")[0].endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(r.content))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    else:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.content, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "aside"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return text[:max_chars_per_doc]


def chunk_text(text, max_chars=500):
    text = (text or "").strip()
    if not text:
        return []
    paras = [p.strip() for p in text.replace("\r", "").split("\n") if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 1 <= max_chars:
            buf = (buf + "\n" + p).strip()
        else:
            if buf:
                chunks.append(buf); buf = ""
            if len(p) <= max_chars:
                buf = p
            else:
                for i in range(0, len(p), max_chars):
                    chunks.append(p[i:i + max_chars])
    if buf:
        chunks.append(buf)
    return chunks


def rebuild_with_new_chunks(base_corpus, base_index, new_chunks, embedding_model):
    from rank_bm25 import BM25Okapi
    full_corpus = list(base_corpus) + list(new_chunks)
    new_emb = embedding_model.encode(new_chunks).astype("float32")
    index_new = faiss.clone_index(base_index)
    index_new.add(new_emb)
    bm25_new = BM25Okapi([c.split(" ") for c in full_corpus])
    return full_corpus, index_new, bm25_new


def faiss_index_to_bytes(index):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".index"); tmp.close()
    faiss.write_index(index, tmp.name)
    with open(tmp.name, "rb") as f:
        data = f.read()
    os.unlink(tmp.name)
    return data


def get_dev_passcode():
    try:
        return st.secrets.get("DEV_PASSCODE", None)
    except Exception:
        return None


# ------------------------------------------------------------------
# เขียนไฟล์กลับ GitHub อัตโนมัติ (ทำให้ข้อมูลถาวร) ผ่าน GitHub Contents API
# ------------------------------------------------------------------
def gh_conf():
    """อ่านค่าคอนฟิก GitHub จาก Secrets (มีค่า default เป็น repo ปัจจุบัน)"""
    try:
        owner = st.secrets.get("GH_OWNER", "premanan4758-gif")
        repo = st.secrets.get("GH_REPO", "Lam-pao-dam")
        branch = st.secrets.get("GH_BRANCH", "main")
        token = st.secrets.get("GH_TOKEN", None)
    except Exception:
        owner, repo, branch, token = "premanan4758-gif", "Lam-pao-dam", "main", None
    return owner, repo, branch, token


def _gh_api(method, url, token, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read().decode())


def github_put_file(token, owner, repo, branch, path, content_bytes, message):
    """สร้าง/อัปเดตไฟล์ใน repo (ดึง sha เดิมก่อนถ้ามี เพื่ออัปเดตทับ)"""
    base = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
    sha = None
    try:
        info = _gh_api("GET", base + f"?ref={branch}", token)
        sha = info.get("sha")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    payload = {
        "message": message,
        "content": base64.b64encode(content_bytes).decode(),
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha
    return _gh_api("PUT", base, token, payload)


# ==================================================================
# STATE + STYLE
# ==================================================================
if "key_ok" not in st.session_state:
    st.session_state.key_ok = False
    st.session_state.verified_key = ""
    st.session_state.verify_msg = ""
if "dev_ok" not in st.session_state:
    st.session_state.dev_ok = False

inject_css()
embedding_model = load_embedding_model()

# ==================================================================
# SIDEBAR
# ==================================================================
with st.sidebar:
    st.header("🔑 Connect API Key")
    api_key = st.text_input("Anthropic API Key ของคุณ", type="password",
                            help="key It only stays within the session and is not saved to the server.")
    model = st.text_input("Model", value=MODEL_NAME_DEFAULT)

    if st.button("ตรวจสอบ & เชื่อมต่อ", type="primary", use_container_width=True):
        if not api_key.strip():
            st.session_state.key_ok = False
            st.session_state.verify_msg = "Please enter your API Key first."
        else:
            with st.spinner("Checking key and credits. ..."):
                ok, msg = verify_api_key(api_key.strip(), model.strip())
            st.session_state.key_ok = ok
            st.session_state.verify_msg = msg
            st.session_state.verified_key = api_key.strip() if ok else ""
    if st.session_state.verify_msg:
        (st.success if st.session_state.key_ok else st.error)(st.session_state.verify_msg)

    st.divider()
    st.header("⚙️ การตั้งค่า")
    lang = st.radio("ภาษาคำตอบ", ["ไทย", "English"], horizontal=True)
    lang_key = "th" if lang == "ไทย" else "en"
    top_k = st.slider("จำนวน chunk (top-k) รอบแรก", 1, 8, 1)
    strict_only = st.checkbox("โหมด Strict RAG อย่างเดียว (ไม่เปิดรอบแก้มือ 70:30)", value=False)
    max_tokens = st.slider("max_tokens", 512, 4096, 2048, step=256)

    st.divider()
    with st.expander("🛠️ โหมดนักพัฒนา (อัปเดตข้อมูล)"):
        dev_pass = get_dev_passcode()
        if dev_pass is None:
            st.info("ยังไม่ได้ตั้งรหัสนักพัฒนา\nไปตั้งที่ Manage app > Settings > Secrets\n"
                    'ใส่บรรทัด:  DEV_PASSCODE = "รหัสของคุณ"')
        else:
            code_in = st.text_input("รหัสนักพัฒนา", type="password")
            if st.button("ปลดล็อกโหมดนักพัฒนา", use_container_width=True):
                st.session_state.dev_ok = (code_in == dev_pass)
                if not st.session_state.dev_ok:
                    st.error("รหัสไม่ถูกต้อง")
            if st.session_state.dev_ok:
                st.success("ปลดล็อกแล้ว — ดูส่วนอัปเดตข้อมูลท้ายหน้าหลัก")

# ==================================================================
# MAIN
# ==================================================================
render_header()

if st.session_state.get("rebuilt"):
    n = len(st.session_state["rebuilt"][0])
    st.info(f"ℹ️ กำลังใช้คอร์ปัสที่อัปเดตในเซสชันนี้ ({n} chunks) — ยังไม่ถาวรจนกว่าจะ commit ไฟล์ใหม่ขึ้น GitHub")

if not st.session_state.key_ok:
    st.warning(
        "🔒 Please enter your **Anthropic API Key** in the left-hand sidebar and click **Check & Connect** before use.\n\n"
        "- Don't have a key yet? You can create one here. console.anthropic.com > API Keys\n"
        "- key Works but out of credit? Top up at... console.anthropic.com > Billing Then check again."
    )
else:
    client = anthropic.Anthropic(api_key=st.session_state.verified_key)

    st.markdown("##### เลือกหมวดคำถามตัวอย่าง หรือพิมพ์คำถามเอง")
    examples = {
        "🏞️ GEN ข้อมูลทั่วไป": "เขื่อนลำปาวตั้งอยู่ที่จังหวัดใด อำเภอใด และมีหน่วยงานใดเป็นเจ้าของ/ผู้ดูแล?",
        "💦 HYD อุทกวิทยา": "ความจุของอ่างเก็บน้ำเขื่อนลำปาวที่ระดับ Maximum, Normal และ Minimum มีค่าเท่าใด (MCM)?",
        "🛟 SAF ความปลอดภัย": "เขื่อนลำปาวมีเกณฑ์การระบายน้ำเพื่อความปลอดภัยอย่างไร?",
        "📈 OPT การบริหาร": "แนวทางการบริหารจัดการน้ำเขื่อนลำปาวในช่วงฤดูแล้งควรเป็นอย่างไร?",
    }
    if "question" not in st.session_state:
        st.session_state.question = ""
    cols = st.columns(len(examples))
    for c, (cat, q) in zip(cols, examples.items()):
        if c.button(cat, use_container_width=True, help=q):
            st.session_state.question = q

    question = st.text_area("พิมพ์คำถามเกี่ยวกับเขื่อนลำปาว", value=st.session_state.question, height=95)
    run = st.button("🔍 ถามคำถาม", type="primary")

    if run:
        if not question.strip():
            st.warning("Please type your question.")
        else:
            try:
                corpus, index, bm25 = get_active_resources(embedding_model)
            except FileNotFoundError as e:
                st.error(f"หาไฟล์ pipeline ไม่เจอ: {e}")
                st.stop()

            P = SYS_PROMPTS[lang_key]
            t0 = time.time()
            ctx1, src1 = retrieve(question, corpus, embedding_model, index, bm25, top_k)
            if lang_key == "th":
                user_msg_1 = f"[บริบทข้อมูล]:\n{ctx1}\n\nคำถาม: {question}\nคำตอบของคุณ:"
            else:
                user_msg_1 = f"[CONTEXT]:\n{ctx1}\n\nQuestion: {question}\nYour answer:"

            with st.spinner("Pass 1: Strict RAG ..."):
                try:
                    answer = ask_claude(client, model, P["strict"], user_msg_1, 0.0, max_tokens)
                    err = None
                except Exception as e:
                    answer, err = "", str(e)
            if err:
                st.error(f"เรียก Claude ไม่สำเร็จ: {err}")
                st.stop()

            used_pass, sources = "Pass 1 — Strict RAG (100%)", src1
            if (P["not_found"] in answer or answer == "") and not strict_only:
                ctx2, src2 = retrieve(question, corpus, embedding_model, index, bm25, max(top_k, 3))
                if lang_key == "th":
                    user_msg_2 = (
                        f"[คีย์เวิร์ดดั้งเดิม]: {question}\n[บริบทข้อมูลขยายขอบเขต 70%]:\n{ctx2}\n\n"
                        f"คำถาม: {question}\n\nคำสั่งวิศวกร:\nโปรดตอบโดยผสมข้อมูลจากบริบท 70% "
                        f"และวิเคราะห์/เชื่อมโยงเชิงเทคนิคอีก 30% เพื่อเติมเต็มคำตอบให้สมบูรณ์:"
                    )
                else:
                    user_msg_2 = (
                        f"[ORIGINAL KEYWORDS]: {question}\n[EXPANDED CONTEXT 70%]:\n{ctx2}\n\n"
                        f"Question: {question}\n\nEngineer instruction:\nCombine 70% from the context "
                        f"with 30% from your technical analysis/reasoning to complete the answer:"
                    )
                with st.spinner("Pass 2: Hybrid 70:30 ..."):
                    try:
                        answer = ask_claude(client, model, P["hybrid"], user_msg_2, 0.3, max_tokens)
                        used_pass, sources = "Pass 2 — Hybrid 70:30 (RAG ไม่พบในรอบแรก)", src2
                    except Exception as e:
                        st.error(f"เรียก Claude รอบแก้มือไม่สำเร็จ: {e}")

            elapsed = time.time() - t0
            st.markdown("#### 📝 คำตอบ")
            st.success(answer)
            m1, m2, m3 = st.columns(3)
            m1.metric("โหมดที่ใช้", used_pass.split(" — ")[0])
            m2.metric("เวลา (วินาที)", f"{elapsed:.1f}")
            m3.metric("จำนวนแหล่งอ้างอิง", len(sources))
            st.caption(used_pass)

            with st.expander(f"📄 แหล่งอ้างอิงที่ดึงมา ({len(sources)} chunks) — ตรวจสอบย้อนกลับได้", expanded=True):
                if not sources:
                    st.write("— ไม่มี chunk ที่ดึงได้ —")
                for s in sorted(sources, key=lambda x: -x["bm25_score"]):
                    tag = "FAISS" if s["in_faiss"] else ""
                    st.markdown(f"**Chunk #{s['chunk_id']}** &nbsp; `BM25={s['bm25_score']:.2f}` {tag}")
                    st.write(s["text"])
                    st.divider()

            st.info("💡 The answer is based on the corpus above, if it's in mode. Hybrid 70:30 "
                    "Please review the 30% analysis section before using it as a reference in your research.")

# ==================================================================
# ส่วนอัปเดตข้อมูล (นักพัฒนา)
# ==================================================================
if st.session_state.get("dev_ok"):
    st.divider()
    st.header("🛠️ อัปเดตข้อมูล (โหมดนักพัฒนา)")
    st.caption("เพิ่มเอกสารใหม่ → rebuild index → ดาวน์โหลด 3 ไฟล์ไป commit กลับ GitHub ให้ถาวร")
    st.warning(
        "ข้อควรทราบ:\n"
        "1. การ rebuild ในหน้านี้ **มีผลชั่วคราวในเซสชันนี้** จะถาวรเมื่อ commit ไฟล์ใหม่ขึ้น repo แล้ว reboot\n"
        "2. ตรวจเนื้อหาก่อนเพิ่มเสมอ — ข้อมูลผิดทำให้คำตอบผิดตามหลัก grounded\n"
        "3. BM25 rebuild ใช้ BM25Okapi + tokenization split(' ') หากเฟส 2 เดิมใช้ค่าต่างจากนี้ ผลอาจไม่ตรงเป๊ะ"
    )

    up = st.file_uploader("อัปโหลดไฟล์ข้อความ (.txt) หรือไฟล์ chunk (.csv ที่มีคอลัมน์ content)",
                          type=["txt", "csv"], accept_multiple_files=True)
    pasted = st.text_area("หรือวางข้อความใหม่ที่นี่", height=140)
    max_chars = st.slider("ความยาวสูงสุดต่อ chunk (อักขระ) สำหรับ .txt/ข้อความวาง/เว็บ", 200, 1200, 500, step=50)

    # ---- เพิ่มจากลิงก์ออนไลน์ (แบบ A) ----
    st.markdown("**🌐 เพิ่มจากลิงก์ออนไลน์** (รองรับหน้าเว็บและ PDF — แนบ URL ต้นทางไว้หัวทุก chunk)")
    st.caption("ใช้เฉพาะแหล่งที่เผยแพร่/อนุญาตได้ (เว็บราชการ กรมชลประทาน ข้อมูลเปิด) — หลีกเลี่ยงเนื้อหามีลิขสิทธิ์")
    urls_raw = st.text_area("วาง URL (1 บรรทัด = 1 ลิงก์)", height=90, key="urls_raw")
    if st.button("🌐 ดึงข้อมูลจากลิงก์"):
        st.session_state["url_chunks"] = []
        urls = [u.strip() for u in urls_raw.splitlines() if u.strip()]
        for u in urls:
            try:
                txt = fetch_url_text(u)
                cks = [f"[ที่มา/SOURCE: {u}]\n{c}" for c in chunk_text(txt, max_chars)]
                st.session_state["url_chunks"] += cks
                st.success(f"ดึงสำเร็จ: {u} → {len(cks)} chunks")
            except ModuleNotFoundError as e:
                st.error(f"ขาดไลบรารี ({e}) — เพิ่ม requests, beautifulsoup4, pypdf ใน requirements.txt แล้ว reboot")
            except Exception as e:
                st.error(f"ดึงไม่สำเร็จ: {u}\n{e}")
    url_chunks = st.session_state.get("url_chunks", [])
    if url_chunks:
        st.info(f"มี chunk จากลิงก์ที่ดึงไว้ {len(url_chunks)} อัน (จะถูกรวมตอนสร้าง index)")

    new_chunks = []
    if up:
        for f in up:
            if f.name.lower().endswith(".csv"):
                try:
                    dfu = pd.read_csv(f)
                    if "content" in dfu.columns:
                        new_chunks += dfu["content"].astype(str).tolist()
                    else:
                        st.error(f"{f.name}: ไม่มีคอลัมน์ 'content'")
                except Exception as e:
                    st.error(f"อ่าน {f.name} ไม่ได้: {e}")
            else:
                new_chunks += chunk_text(f.read().decode("utf-8", errors="ignore"), max_chars)
    if pasted.strip():
        new_chunks += chunk_text(pasted, max_chars)
    new_chunks += url_chunks  # รวม chunk ที่ดึงจากลิงก์
    new_chunks = [c.strip() for c in new_chunks if c and c.strip()]

    if new_chunks:
        st.info(f"เตรียมเพิ่ม {len(new_chunks)} chunks")
        with st.expander("ดูตัวอย่าง chunk ใหม่ (5 อันแรก)"):
            for i, c in enumerate(new_chunks[:5]):
                st.markdown(f"**#{i+1}**"); st.write(c)

    if st.button("♻️ สร้าง index ใหม่ (เพิ่ม chunk เข้าคอร์ปัส)", type="primary", disabled=not new_chunks):
        try:
            base_corpus, base_index, _ = load_resources()
        except FileNotFoundError as e:
            st.error(f"หาไฟล์ฐานไม่เจอ: {e}")
            st.stop()
        with st.spinner("กำลัง embed + rebuild index ..."):
            full_corpus, index_new, bm25_new = rebuild_with_new_chunks(
                base_corpus, base_index, new_chunks, embedding_model)
        st.session_state["rebuilt"] = (full_corpus, index_new, bm25_new)
        st.success(f"rebuild สำเร็จ! คอร์ปัสใหม่ {len(full_corpus)} chunks "
                   f"(เดิม {len(base_corpus)} + เพิ่ม {len(new_chunks)}) — ทดสอบถามได้ทันทีด้านบน")

    if st.session_state.get("rebuilt"):
        full_corpus, index_new, bm25_new = st.session_state["rebuilt"]
        st.subheader("⬇️ ดาวน์โหลดไฟล์ใหม่ไป commit กลับ GitHub (ทำให้ถาวร)")
        csv_bytes = pd.DataFrame({"content": full_corpus}).to_csv(index=False).encode("utf-8")
        c1, c2, c3 = st.columns(3)
        c1.download_button("processed_chunks.csv", csv_bytes, "processed_chunks.csv", "text/csv", use_container_width=True)
        c2.download_button("faiss_index.index", faiss_index_to_bytes(index_new), "faiss_index.index",
                           "application/octet-stream", use_container_width=True)
        c3.download_button("bm25_engine.pkl", pickle.dumps(bm25_new), "bm25_engine.pkl",
                           "application/octet-stream", use_container_width=True)
        st.caption("นำ 3 ไฟล์นี้ไปแทนที่ไฟล์เดิมใน repo → commit → reboot เพื่อให้ทุกคนได้ข้อมูลใหม่ถาวร")

        st.divider()
        st.subheader("🚀 เผยแพร่ขึ้น GitHub อัตโนมัติ (ทำให้ถาวรทันที ไม่ต้องดาวน์โหลด/commit เอง)")
        owner, repo, branch, token = gh_conf()
        if not token:
            st.info(
                "ยังไม่ได้ตั้ง GitHub token — ไปที่ Manage app > Settings > Secrets แล้วใส่:\n"
                'GH_TOKEN = "github_pat_xxx"\n'
                "แนะนำใช้ Fine-grained PAT จำกัดเฉพาะ repo นี้ + สิทธิ์ Repository contents: Read and write เท่านั้น\n"
                "(ถ้าไม่ตั้ง ใช้วิธีดาวน์โหลดแล้ว commit เองด้านบนได้)"
            )
        else:
            st.caption(f"จะ commit ไปที่ {owner}/{repo} (branch {branch}) แล้ว Streamlit จะ redeploy อัตโนมัติ")
            if st.button("🚀 commit 3 ไฟล์ขึ้น GitHub", type="primary"):
                try:
                    with st.spinner("กำลัง commit ขึ้น GitHub ..."):
                        github_put_file(token, owner, repo, branch, "processed_chunks.csv",
                                        csv_bytes, "Update corpus via dashboard")
                        github_put_file(token, owner, repo, branch, "faiss_index.index",
                                        faiss_index_to_bytes(index_new), "Update FAISS index via dashboard")
                        github_put_file(token, owner, repo, branch, "bm25_engine.pkl",
                                        pickle.dumps(bm25_new), "Update BM25 via dashboard")
                    st.success("commit สำเร็จ! Streamlit จะ redeploy อัตโนมัติใน 1-2 นาที "
                               "ข้อมูลใหม่จะถาวรสำหรับผู้ใช้ทุกคน")
                except Exception as e:
                    st.error(f"commit ไม่สำเร็จ: {e}\n"
                             "อาจเพราะไฟล์ใหญ่เกินขีดจำกัด GitHub Contents API (~ไม่กี่สิบ MB) "
                             "หรือ token ไม่มีสิทธิ์ — ใช้วิธีดาวน์โหลดแล้ว commit เองด้านบนแทนได้")
