# -*- coding: utf-8 -*-
"""
Lam Pao Dam Q&A Dashboard (multi-user / bring-your-own-key)
===========================================================
Dashboard ตอบคำถามงานเขื่อนลำปาว โดยใช้ RAG pipeline เดิม (FAISS + BM25 two-pass)
ต่อกับ Claude (claude-sonnet-4-6)

ผู้ใช้ต้องกรอก Anthropic API Key ของตัวเอง ระบบจะตรวจสอบ key + เครดิตก่อน
ถ้า key ผิดหรือเครดิตหมด จะบล็อกและแจ้งให้ไปเติมก่อน

วิธีรัน (local):
    pip install streamlit anthropic sentence-transformers faiss-cpu pandas openpyxl numpy
    streamlit run dam_dashboard.py

Deploy: Streamlit Community Cloud / Hugging Face Spaces
ไฟล์ที่ต้องอยู่โฟลเดอร์เดียวกัน:
    processed_chunks.csv, faiss_index.index, bm25_engine.pkl
"""

import os
import time
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import anthropic

st.set_page_config(page_title="Lam Pao Dam Q&A", page_icon="💧", layout="wide")

MODEL_NAME_DEFAULT = "claude-sonnet-4-6"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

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
# ตรวจสอบ API Key + เครดิต (ยิงคำขอเล็กสุด 1 token)
# ------------------------------------------------------------------
def verify_api_key(api_key, model):
    """
    คืน (ok: bool, message: str)
    วิธี: ยิง messages.create แบบ max_tokens=1 ซึ่งถูกสุด แล้วแยกชนิด error
    - สำเร็จ            -> key ใช้ได้ + มีเครดิต
    - AuthenticationError -> key ผิด/หมดอายุ
    - 400 credit balance -> เครดิตหมด ต้องไปเติม
    """
    try:
        client = anthropic.Anthropic(api_key=api_key)
        client.messages.create(
            model=model,
            max_tokens=1,
            messages=[{"role": "user", "content": "ping"}],
        )
        return True, "API Key ใช้งานได้และมีเครดิตเพียงพอ"
    except anthropic.AuthenticationError:
        return False, "API Key ไม่ถูกต้องหรือถูกยกเลิก — โปรดตรวจสอบ key อีกครั้ง"
    except anthropic.PermissionError:
        return False, "API Key นี้ไม่มีสิทธิ์เข้าถึงโมเดลที่เลือก"
    except anthropic.BadRequestError as e:
        msg = str(e).lower()
        if "credit" in msg or "balance" in msg or "billing" in msg:
            return False, ("เครดิตในบัญชีไม่พอ (credit balance too low) — "
                           "โปรดไปเติมเครดิตที่ console.anthropic.com > Billing ก่อนใช้งาน")
        return False, f"คำขอไม่ถูกต้อง: {e}"
    except anthropic.RateLimitError:
        return False, "ถูกจำกัดอัตราการเรียก (rate limit) ชั่วคราว โปรดลองใหม่อีกครั้ง"
    except Exception as e:
        return False, f"ตรวจสอบ key ไม่สำเร็จ: {e}"


@st.cache_resource(show_spinner="กำลังโหลดโมเดลและดัชนี RAG ...")
def load_resources():
    df_chunks = pd.read_csv("processed_chunks.csv", encoding="utf-8")
    corpus = df_chunks["content"].astype(str).tolist()
    embedding_model = SentenceTransformer(EMBED_MODEL, device="cpu")
    index = faiss.read_index("faiss_index.index")
    with open("bm25_engine.pkl", "rb") as f:
        bm25 = pickle.load(f)
    return corpus, embedding_model, index, bm25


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
# สถานะการยืนยัน key ใน session
# ------------------------------------------------------------------
if "key_ok" not in st.session_state:
    st.session_state.key_ok = False
    st.session_state.verified_key = ""
    st.session_state.verify_msg = ""

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.header("🔑 เชื่อมต่อ API Key")
    api_key = st.text_input(
        "Anthropic API Key ของคุณ",
        type="password",
        help="key อยู่แค่ใน session ไม่ถูกบันทึกลงเซิร์ฟเวอร์ | เอาจาก console.anthropic.com",
    )
    model = st.text_input("Model", value=MODEL_NAME_DEFAULT)

    if st.button("ตรวจสอบ & เชื่อมต่อ", type="primary", use_container_width=True):
        if not api_key.strip():
            st.session_state.key_ok = False
            st.session_state.verify_msg = "กรุณากรอก API Key ก่อน"
        else:
            with st.spinner("กำลังตรวจสอบ key และเครดิต ..."):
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
    st.caption("Pipeline: FAISS + BM25 (hybrid) → Claude | two-pass เดิม")

# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
st.title("💧 Lam Pao Dam Q&A Dashboard")
st.caption("ระบบตอบคำถามงานเขื่อนลำปาว — คำตอบ grounded จากคอร์ปัสจริง พร้อมแสดงแหล่งอ้างอิงทุกครั้ง")

# ---- ประตูตรวจ key: ถ้ายังไม่ผ่าน บล็อกการใช้งาน ----
if not st.session_state.key_ok:
    st.warning(
        "🔒 กรุณากรอก **Anthropic API Key** ของคุณในแถบด้านซ้าย แล้วกด **ตรวจสอบ & เชื่อมต่อ** ก่อนใช้งาน\n\n"
        "- ยังไม่มี key? สร้างได้ที่ console.anthropic.com > API Keys\n"
        "- key ใช้ได้แต่เครดิตหมด? ไปเติมที่ console.anthropic.com > Billing แล้วตรวจสอบใหม่"
    )
    st.stop()

# ---- ผ่านแล้ว: ใช้งานได้ปกติ ----
client = anthropic.Anthropic(api_key=st.session_state.verified_key)

examples = {
    "GEN": "เขื่อนลำปาวตั้งอยู่ที่จังหวัดใด อำเภอใด และมีหน่วยงานใดเป็นเจ้าของ/ผู้ดูแล?",
    "HYD": "ความจุของอ่างเก็บน้ำเขื่อนลำปาวที่ระดับ Maximum, Normal และ Minimum มีค่าเท่าใด (MCM)?",
    "SAF": "เขื่อนลำปาวมีเกณฑ์การระบายน้ำเพื่อความปลอดภัยอย่างไร?",
    "OPT": "แนวทางการบริหารจัดการน้ำเขื่อนลำปาวในช่วงฤดูแล้งควรเป็นอย่างไร?",
}
if "question" not in st.session_state:
    st.session_state.question = ""
cols = st.columns(len(examples))
for c, (cat, q) in zip(cols, examples.items()):
    if c.button(cat, use_container_width=True, help=q):
        st.session_state.question = q

question = st.text_area("พิมพ์คำถามเกี่ยวกับเขื่อนลำปาว", value=st.session_state.question, height=90)
run = st.button("🔍 ถาม", type="primary")

if run:
    if not question.strip():
        st.warning("กรุณาพิมพ์คำถาม")
        st.stop()
    try:
        corpus, embedding_model, index, bm25 = load_resources()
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
        except anthropic.BadRequestError as e:
            answer, err = "", (f"เครดิตหมดระหว่างใช้งาน โปรดไปเติมเครดิต | {e}"
                               if "credit" in str(e).lower() or "balance" in str(e).lower()
                               else f"คำขอไม่ถูกต้อง: {e}")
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

    st.info(
        "💡 คำตอบอ้างอิงจากคอร์ปัสข้างต้น หากเป็นโหมด Hybrid 70:30 "
        "โปรดตรวจสอบส่วนวิเคราะห์ 30% ก่อนนำไปใช้อ้างอิงในงานวิจัย"
    )
