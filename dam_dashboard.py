# -*- coding: utf-8 -*-
"""
Lam Pao Dam Q&A Dashboard — bilingual (TH/EN) + hierarchical multi-agent
Router agent -> 5 domain specialists (GEN/HYD/RC/SAF/OPT), same base LLM (claude-sonnet-4-6),
role-specialized prompts, grounded RAG (FAISS+BM25) two-pass. + developer data panel.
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
# ข้อความ 2 ภาษา
# ==================================================================
TR = {
    "th": {
        "lang_label": "ภาษา / Language",
        "connect_key": "🔑 เชื่อมต่อ API Key",
        "api_key_label": "Anthropic API Key ของคุณ",
        "api_key_help": "key อยู่แค่ใน session ไม่ถูกบันทึกลงเซิร์ฟเวอร์",
        "verify_btn": "ตรวจสอบ & เชื่อมต่อ",
        "need_key": "กรุณากรอก API Key ก่อน",
        "settings": "⚙️ การตั้งค่า",
        "agent_label": "🤖 Agent (ผู้ตอบ)",
        "agent_auto": "อัตโนมัติ (Router)",
        "router_spin": "Router: กำลังจัดประเภทคำถาม ...",
        "routed_to": "🧭 ส่งต่อให้",
        "topk": "จำนวน chunk (top-k) รอบแรก",
        "strict": "โหมด Strict RAG อย่างเดียว (ไม่เปิดรอบแก้มือ 70:30)",
        "dev_expander": "🛠️ โหมดนักพัฒนา (อัปเดตข้อมูล)",
        "dev_no_pass": ('ยังไม่ได้ตั้งรหัสนักพัฒนา\nไปตั้งที่ Manage app > Settings > Secrets\n'
                        'ใส่บรรทัด:  DEV_PASSCODE = "รหัสของคุณ"'),
        "dev_pass": "รหัสนักพัฒนา", "dev_unlock": "ปลดล็อกโหมดนักพัฒนา",
        "dev_wrong": "รหัสไม่ถูกต้อง", "dev_unlocked": "ปลดล็อกแล้ว — ดูส่วนอัปเดตข้อมูลท้ายหน้าหลัก",
        "hero_title": "💧 ระบบตอบคำถามเขื่อนลำปาว",
        "hero_sub": "ระบบ Multi-Agent (Router + 5 ผู้เชี่ยวชาญ) ตอบอ้างอิงจากคอร์ปัสจริง (RAG) พร้อมแสดงแหล่งอ้างอิงและ agent ที่ตอบทุกครั้ง",
        "hero_badge": "Multi-Agent · Claude claude-sonnet-4-6",
        "rebuilt_info": "ℹ️ กำลังใช้คอร์ปัสที่อัปเดตในเซสชันนี้ ({n} chunks) — ยังไม่ถาวรจนกว่าจะ commit ขึ้น GitHub",
        "key_gate": ("🔒 กรุณากรอก **Anthropic API Key** ของคุณในแถบด้านซ้าย แล้วกด **ตรวจสอบ & เชื่อมต่อ** ก่อนใช้งาน\n\n"
                     "- ยังไม่มี key? สร้างได้ที่ console.anthropic.com > API Keys\n"
                     "- key ใช้ได้แต่เครดิตหมด? ไปเติมที่ console.anthropic.com > Billing แล้วตรวจสอบใหม่"),
        "pick_examples": "##### เลือกหมวดคำถามตัวอย่าง หรือพิมพ์คำถามเอง",
        "q_label": "พิมพ์คำถามเกี่ยวกับเขื่อนลำปาว",
        "ask_btn": "🔍 ถามคำถาม", "need_q": "กรุณาพิมพ์คำถาม",
        "no_files": "หาไฟล์ pipeline ไม่เจอ: ",
        "claude_fail": "เรียก Claude ไม่สำเร็จ: ", "claude_fail2": "เรียก Claude รอบแก้มือไม่สำเร็จ: ",
        "answer_h": "#### 📝 คำตอบ",
        "m_agent": "Agent", "m_mode": "โหมดที่ใช้", "m_time": "เวลา (วินาที)", "m_src": "จำนวนแหล่งอ้างอิง",
        "pass1": "Pass 1 — Strict RAG (100%)", "pass2": "Pass 2 — Hybrid 70:30 (RAG ไม่พบในรอบแรก)",
        "src_exp": "📄 แหล่งอ้างอิงที่ดึงมา ({n} chunks) — ตรวจสอบย้อนกลับได้",
        "no_chunk": "— ไม่มี chunk ที่ดึงได้ —",
        "answer_note": "💡 คำตอบ grounded จากคอร์ปัส หากเป็น Hybrid 70:30 โปรดตรวจส่วนวิเคราะห์ 30% ก่อนอ้างอิงในงานวิจัย",
        "vf_ok": "API Key ใช้งานได้และมีเครดิตเพียงพอ",
        "vf_auth": "API Key ไม่ถูกต้องหรือถูกยกเลิก — โปรดตรวจสอบ key อีกครั้ง",
        "vf_perm": "API Key นี้ไม่มีสิทธิ์เข้าถึงโมเดลที่เลือก",
        "vf_credit": "เครดิตในบัญชีไม่พอ — โปรดไปเติมที่ console.anthropic.com > Billing ก่อนใช้งาน",
        "vf_bad": "คำขอไม่ถูกต้อง: ", "vf_rate": "ถูกจำกัดอัตราการเรียกชั่วคราว โปรดลองใหม่",
        "vf_err": "ตรวจสอบ key ไม่สำเร็จ: ",
        "dev_h": "🛠️ อัปเดตข้อมูล (โหมดนักพัฒนา)",
        "dev_cap": "เพิ่มเอกสารใหม่ → rebuild index → ดาวน์โหลด/commit กลับ GitHub ให้ถาวร",
        "dev_warn": ("ข้อควรทราบ:\n1. rebuild ในหน้านี้ **ชั่วคราวในเซสชันนี้** จะถาวรเมื่อ commit ไฟล์ใหม่แล้ว reboot\n"
                     "2. ตรวจเนื้อหาก่อนเพิ่มเสมอ — ข้อมูลผิดทำให้คำตอบผิด\n3. BM25 ใช้ BM25Okapi + split(' ')"),
        "up_label": "อัปโหลด .txt หรือ .csv (มีคอลัมน์ content)",
        "paste_label": "หรือวางข้อความใหม่ที่นี่",
        "maxchars_label": "ความยาวสูงสุดต่อ chunk (อักขระ)",
        "url_head": "**🌐 เพิ่มจากลิงก์ออนไลน์** (เว็บ/PDF — แนบ URL ต้นทางหัวทุก chunk)",
        "url_cap": "ใช้เฉพาะแหล่งที่เผยแพร่/อนุญาตได้ — หลีกเลี่ยงเนื้อหามีลิขสิทธิ์",
        "url_label": "วาง URL (1 บรรทัด = 1 ลิงก์)", "url_btn": "🌐 ดึงข้อมูลจากลิงก์",
        "url_ok": "ดึงสำเร็จ: {u} → {n} chunks",
        "url_missing": "ขาดไลบรารี ({e}) — เพิ่ม requests, beautifulsoup4, pypdf ใน requirements.txt แล้ว reboot",
        "url_fail": "ดึงไม่สำเร็จ: {u}\n{e}", "url_have": "มี chunk จากลิงก์ {n} อัน (จะรวมตอนสร้าง index)",
        "csv_nocol": "{f}: ไม่มีคอลัมน์ 'content'", "csv_readfail": "อ่าน {f} ไม่ได้: {e}",
        "prep": "เตรียมเพิ่ม {n} chunks", "preview_exp": "ดูตัวอย่าง chunk ใหม่ (5 อันแรก)",
        "rebuild_btn": "♻️ สร้าง index ใหม่ (เพิ่ม chunk)", "base_notfound": "หาไฟล์ฐานไม่เจอ: ",
        "rebuild_spin": "กำลัง embed + rebuild index ...",
        "rebuild_ok": "rebuild สำเร็จ! คอร์ปัสใหม่ {a} chunks (เดิม {b} + เพิ่ม {c})",
        "dl_head": "⬇️ ดาวน์โหลดไฟล์ใหม่ไป commit กลับ GitHub",
        "dl_cap": "แทนที่ไฟล์เดิมใน repo → commit → reboot",
        "gh_head": "🚀 เผยแพร่ขึ้น GitHub อัตโนมัติ (ถาวรทันที)",
        "gh_notoken": ('ยังไม่ได้ตั้ง GitHub token — Manage app > Settings > Secrets ใส่:\n'
                       'GH_TOKEN = "github_pat_xxx"  (Fine-grained, repo นี้, Contents: Read and write)'),
        "gh_cap": "จะ commit ไปที่ {o}/{r} (branch {b}) แล้ว redeploy อัตโนมัติ",
        "gh_btn": "🚀 commit 3 ไฟล์ขึ้น GitHub", "gh_spin": "กำลัง commit ...",
        "gh_ok": "commit สำเร็จ! redeploy อัตโนมัติใน 1-2 นาที ข้อมูลใหม่จะถาวร",
        "gh_fail": "commit ไม่สำเร็จ: {e}\nอาจไฟล์ใหญ่เกิน API หรือ token ไม่มีสิทธิ์ — ใช้ดาวน์โหลด+commit เองแทนได้",
        "examples": {
            "🏞️ GEN ข้อมูลทั่วไป": "เขื่อนลำปาวตั้งอยู่ที่จังหวัดใด อำเภอใด และมีหน่วยงานใดเป็นเจ้าของ/ผู้ดูแล?",
            "💦 HYD อุทกวิทยา": "ความจุของอ่างเก็บน้ำเขื่อนลำปาวที่ระดับ Maximum, Normal และ Minimum มีค่าเท่าใด (MCM)?",
            "📐 RC Rule Curve": "URC และ LRC ของเขื่อนลำปาวคืออะไร และใช้ควบคุมความเสี่ยงต่างกันอย่างไร?",
            "🛟 SAF ความปลอดภัย": "เขื่อนลำปาวมีเกณฑ์การระบายน้ำเพื่อความปลอดภัยอย่างไร?",
            "📈 OPT การบริหาร": "แนวทางการบริหารจัดการน้ำเขื่อนลำปาวในช่วงฤดูแล้งควรเป็นอย่างไร?",
        },
    },
    "en": {
        "lang_label": "ภาษา / Language",
        "connect_key": "🔑 Connect API Key",
        "api_key_label": "Your Anthropic API Key",
        "api_key_help": "The key stays in your session only; not saved on the server",
        "verify_btn": "Check & Connect", "need_key": "Please enter your API Key first",
        "settings": "⚙️ Settings",
        "agent_label": "🤖 Agent (responder)",
        "agent_auto": "Auto (Router)",
        "router_spin": "Router: classifying the question ...",
        "routed_to": "🧭 Routed to",
        "topk": "Number of chunks (top-k), first pass",
        "strict": "Strict RAG only (disable 70:30 second pass)",
        "dev_expander": "🛠️ Developer mode (update data)",
        "dev_no_pass": ('Developer passcode not set.\nSet at Manage app > Settings > Secrets\n'
                        'Add line:  DEV_PASSCODE = "your-code"'),
        "dev_pass": "Developer passcode", "dev_unlock": "Unlock developer mode",
        "dev_wrong": "Incorrect passcode", "dev_unlocked": "Unlocked — see the data-update section below",
        "hero_title": "💧 Lam Pao Dam Q&A System",
        "hero_sub": "A multi-agent system (Router + 5 specialists) grounded in the actual corpus (RAG), showing sources and the responding agent every time.",
        "hero_badge": "Multi-Agent · Claude claude-sonnet-4-6",
        "rebuilt_info": "ℹ️ Using the corpus updated in this session ({n} chunks) — not permanent until committed to GitHub",
        "key_gate": ("🔒 Enter your **Anthropic API Key** in the left sidebar and click **Check & Connect** before use.\n\n"
                     "- No key yet? Create one at console.anthropic.com > API Keys\n"
                     "- Key valid but out of credit? Top up at console.anthropic.com > Billing, then check again"),
        "pick_examples": "##### Pick a sample question category, or type your own",
        "q_label": "Type your question about Lam Pao Dam",
        "ask_btn": "🔍 Ask", "need_q": "Please type a question",
        "no_files": "Pipeline files not found: ",
        "claude_fail": "Claude call failed: ", "claude_fail2": "Claude second-pass call failed: ",
        "answer_h": "#### 📝 Answer",
        "m_agent": "Agent", "m_mode": "Mode used", "m_time": "Time (s)", "m_src": "Sources",
        "pass1": "Pass 1 — Strict RAG (100%)", "pass2": "Pass 2 — Hybrid 70:30 (not found in first pass)",
        "src_exp": "📄 Retrieved sources ({n} chunks) — traceable",
        "no_chunk": "— No chunks retrieved —",
        "answer_note": "💡 Answer grounded in the corpus. In Hybrid 70:30, verify the 30% analytical part before citing in research.",
        "vf_ok": "API Key is valid and has sufficient credit",
        "vf_auth": "API Key is invalid or revoked — please check again",
        "vf_perm": "This API Key has no access to the selected model",
        "vf_credit": "Insufficient credit — top up at console.anthropic.com > Billing before use",
        "vf_bad": "Bad request: ", "vf_rate": "Rate limited temporarily — please try again",
        "vf_err": "Key verification failed: ",
        "dev_h": "🛠️ Update data (developer mode)",
        "dev_cap": "Add documents → rebuild index → download/commit back to GitHub to persist",
        "dev_warn": ("Notes:\n1. Rebuilding here is **temporary this session**; persists once committed and rebooted\n"
                     "2. Always review content before adding\n3. BM25 uses BM25Okapi + split(' ')"),
        "up_label": "Upload .txt or .csv (with a 'content' column)",
        "paste_label": "Or paste new text here", "maxchars_label": "Max characters per chunk",
        "url_head": "**🌐 Add from online links** (web/PDF — source URL prepended to each chunk)",
        "url_cap": "Use only permitted/published sources — avoid copyrighted content",
        "url_label": "Paste URLs (1 per line)", "url_btn": "🌐 Fetch from links",
        "url_ok": "Fetched: {u} → {n} chunks",
        "url_missing": "Missing library ({e}) — add requests, beautifulsoup4, pypdf then reboot",
        "url_fail": "Fetch failed: {u}\n{e}", "url_have": "{n} chunks fetched from links (merged when building index)",
        "csv_nocol": "{f}: no 'content' column", "csv_readfail": "Cannot read {f}: {e}",
        "prep": "Ready to add {n} chunks", "preview_exp": "Preview new chunks (first 5)",
        "rebuild_btn": "♻️ Build new index (add chunks)", "base_notfound": "Base files not found: ",
        "rebuild_spin": "Embedding + rebuilding index ...",
        "rebuild_ok": "Rebuild done! New corpus {a} chunks (was {b} + added {c})",
        "dl_head": "⬇️ Download new files to commit back to GitHub",
        "dl_cap": "Replace old files in the repo → commit → reboot",
        "gh_head": "🚀 Publish to GitHub automatically (persist instantly)",
        "gh_notoken": ('GitHub token not set — Manage app > Settings > Secrets add:\n'
                       'GH_TOKEN = "github_pat_xxx"  (Fine-grained, this repo, Contents: Read and write)'),
        "gh_cap": "Will commit to {o}/{r} (branch {b}) and redeploy automatically",
        "gh_btn": "🚀 Commit 3 files to GitHub", "gh_spin": "Committing ...",
        "gh_ok": "Commit succeeded! Redeploy in 1-2 minutes; new data becomes permanent",
        "gh_fail": "Commit failed: {e}\nMay be too large for the API or token lacks permission — use download+commit instead",
        "examples": {
            "🏞️ GEN General": "In which province and district is Lam Pao Dam located, and which agency is its owner/operator?",
            "💦 HYD Hydrology": "What are the reservoir storage capacities of Lam Pao Dam at Maximum, Normal, and Minimum levels (MCM)?",
            "📐 RC Rule Curve": "What are the URC and LRC of Lam Pao Dam, and how do they control different risks?",
            "🛟 SAF Safety": "What are the safety-related water release criteria for Lam Pao Dam?",
            "📈 OPT Operations": "What should be the water management approach for Lam Pao Dam during the dry season?",
        },
    },
}

# ==================================================================
# กฎ grounding (ใช้ร่วมทุก agent) + persona ราย agent
# ==================================================================
SYS_BASE = {
    "th": {
        "strict_rules": ("ข้อบังคับเด็ดขาด:\n"
                         "1. ตอบโดยอ้างอิงข้อเท็จจริงใน 'บริบทข้อมูล' 100% เท่านั้น\n"
                         "2. ห้ามใช้ความรู้เดิม ห้ามเดาตัวเลข ห้ามใส่ความเห็นเพิ่ม\n"
                         "3. หากบริบทไม่มีคำตอบ ให้ตอบว่า 'ไม่พบข้อมูลในเอกสารอ้างอิง' เท่านั้น"),
        "hybrid_rules": ("ข้อบังคับ (รอบแก้มือ):\n"
                         "1. อ้างอิงบริบท 70% เป็นหลัก\n"
                         "2. อีก 30% ใช้การวิเคราะห์/เชื่อมโยงตัวเลขที่มีจริงในเนื้อหา\n"
                         "3. ห้ามเดาตัวเลข/ชนิดเขื่อนใหม่ หรือนำข้อมูลเขื่อนอื่นมา (ถ้าไม่ระบุ ให้บอกว่าไม่มีข้อมูล)"),
        "lang_line": "", "not_found": "ไม่พบข้อมูล",
    },
    "en": {
        "strict_rules": ("Absolute rules:\n"
                         "1. Answer based 100% ONLY on facts in the 'CONTEXT'.\n"
                         "2. Do NOT use prior knowledge, guess numbers, or add opinions.\n"
                         "3. If the context has no answer, reply ONLY: 'No information found in the reference documents'."),
        "hybrid_rules": ("Rules (second pass):\n"
                         "1. Base the answer primarily (70%) on the CONTEXT.\n"
                         "2. Use the other 30% to analyze/connect real numbers present in the content.\n"
                         "3. Do NOT invent numbers/dam type or bring other dams' data (if unspecified, say it is not in the documents)."),
        "lang_line": "\nAlways respond in English.", "not_found": "No information found",
    },
}

AGENTS = {
    "GEN": {"emoji": "🏞️", "label": {"th": "General Agent", "en": "General Agent"},
            "persona": {"th": "คุณคือ General Agent ผู้เชี่ยวชาญข้อมูลทั่วไปของเขื่อนลำปาว (ที่ตั้ง เจ้าของ/ผู้ดูแล โครงสร้างทำนบ ประวัติ ข้อมูลพื้นฐาน)",
                        "en": "You are the General Agent, an expert on general facts of Lam Pao Dam (location, owner/operator, embankment structure, history, basic data)."}},
    "HYD": {"emoji": "💦", "label": {"th": "Hydrology Agent", "en": "Hydrology Agent"},
            "persona": {"th": "คุณคือ Hydrology Agent ผู้เชี่ยวชาญด้านอุทกวิทยาเขื่อนลำปาว (ความจุอ่าง ปริมาณน้ำ inflow/outflow สมดุลน้ำ ค่าตัวเลขหน่วย MCM ระดับน้ำ)",
                        "en": "You are the Hydrology Agent, an expert on Lam Pao Dam hydrology (reservoir capacity, inflow/outflow, water balance, MCM figures, water levels)."}},
    "RC": {"emoji": "📐", "label": {"th": "Rule Curve Agent", "en": "Rule Curve Agent"},
           "persona": {"th": "คุณคือ Rule Curve Agent ผู้เชี่ยวชาญเส้นโค้งเกณฑ์ปฏิบัติการอ่างเก็บน้ำ (Rule Curve, URC/LRC, เกณฑ์ควบคุมระดับน้ำเก็บกัก)",
                       "en": "You are the Rule Curve Agent, an expert on reservoir operating rule curves (Rule Curve, URC/LRC, storage control criteria)."}},
    "SAF": {"emoji": "🛟", "label": {"th": "Safety Agent", "en": "Safety Agent"},
            "persona": {"th": "คุณคือ Safety Agent ผู้เชี่ยวชาญความปลอดภัยเขื่อน (การระบายน้ำเพื่อความปลอดภัย spillway เกณฑ์ฉุกเฉิน การจัดการความเสี่ยงอุทกภัย)",
                        "en": "You are the Safety Agent, an expert on dam safety (safety water release, spillway, emergency criteria, flood risk management)."}},
    "OPT": {"emoji": "📈", "label": {"th": "Optimization Agent", "en": "Optimization Agent"},
            "persona": {"th": "คุณคือ Optimization Agent ผู้เชี่ยวชาญการเพิ่มประสิทธิภาพการบริหารจัดการน้ำ (การจัดสรรน้ำ การวางแผน optimization การบริหารช่วงแล้ง/ฝน)",
                        "en": "You are the Optimization Agent, an expert on water-management optimization (allocation, optimization planning, dry/wet season operation)."}},
}
AGENT_CODES = ["GEN", "HYD", "RC", "SAF", "OPT"]


def build_system(cat, lang, mode):
    B = SYS_BASE[lang]
    persona = AGENTS[cat]["persona"][lang]
    rules = B["strict_rules"] if mode == "strict" else B["hybrid_rules"]
    return f"{persona}\n{rules}{B['lang_line']}"


def classify_question(client, model, question):
    """Router agent: จัดหมวดคำถามเป็น 1 ใน 5 code — ตอบเฉพาะ code"""
    router_sys = (
        "You are a routing agent for a Lam Pao Dam Q&A system. Classify the user's question into EXACTLY ONE "
        "category and reply with ONLY the code, nothing else:\n"
        "GEN = general info (location, owner, structure, history)\n"
        "HYD = hydrology (storage capacity, inflow/outflow, water balance, MCM, levels)\n"
        "RC  = rule curve / reservoir operating curves (URC, LRC)\n"
        "SAF = dam safety (spillway, emergency/safety release, flood risk)\n"
        "OPT = optimization (water allocation, planning, dry-season management)"
    )
    try:
        resp = client.messages.create(model=model, max_tokens=8, temperature=0.0,
                                      system=router_sys, messages=[{"role": "user", "content": question}])
        out = resp.content[0].text.strip().upper()
        for code in AGENT_CODES:
            if code in out:
                return code
    except Exception:
        pass
    return "GEN"


# ==================================================================
# CSS
# ==================================================================
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@400;500;600;700&display=swap');
    :root{ --blue-900:#123A5A; --blue-700:#1F6091; --blue-500:#2C7BB6; --yellow:#F6C445; --yellow-soft:#FFF3CC; }
    html, body, [class*="css"], .stApp, textarea, input, button, select{ font-family:'Sarabun','Segoe UI',sans-serif !important; }
    .stApp{ background:#FFFFFF; }
    .stApp, .stApp p, .stApp li, .stApp label, .stApp .stMarkdown, [data-testid="stCaptionContainer"]{ color:#1B2A3A !important; }
    .stApp h1, .stApp h2, .stApp h3{ color:#123A5A !important; }

    .hero{ position:relative; border-radius:18px; overflow:hidden; text-align:center; background:#FFFFFF;
        padding:26px 30px 46px 30px; margin-bottom:8px; box-shadow:0 6px 22px rgba(0,0,0,.12); border:1px solid #CFE8F7; }
    .hero h1{ font-size:2.15rem; font-weight:700; color:var(--blue-900) !important; margin:0 0 6px 0; line-height:1.2; }
    .hero p{ font-size:1.02rem; color:var(--blue-700) !important; margin:0 auto; max-width:820px; }
    .hero .accent{ display:block; height:5px; width:74px; border-radius:4px; background:var(--yellow); margin:0 auto 14px auto; }
    .hero .wave{ position:absolute; left:0; right:0; bottom:-2px; width:100%; display:block; }
    .hero .badge{ display:inline-block; background:var(--yellow-soft); color:#8A6D00 !important; border:1px solid #F0DFA0;
        padding:3px 12px; border-radius:999px; font-size:.82rem; font-weight:600; margin-top:12px; }

    .stButton > button{ border-radius:10px; font-weight:600; border:1px solid #CFE3F2; transition:all .15s ease; }
    .stButton > button:hover{ transform:translateY(-1px); box-shadow:0 4px 12px rgba(44,123,182,.18); }
    .stButton > button[kind="primary"]{ background:var(--blue-500); border:none; color:#fff; }
    .stButton > button[kind="primary"]:hover{ background:var(--blue-700); }

    [data-testid="stMetric"]{ background:#12324F; border:1px solid #244B6E; border-radius:14px; padding:14px 16px; }
    [data-testid="stMetric"] *{ color:#EAF2FA !important; }
    [data-testid="stMetricValue"]{ color:#BFE3FF !important; font-weight:700; }
    [data-testid="stMetricLabel"]{ color:#BFD6EC !important; }

    /* badge แสดง agent ที่ตอบ */
    .agent-badge{ display:inline-block; background:#EAF6FF; color:#123A5A; border:1px solid #BEE3F7;
        padding:6px 14px; border-radius:999px; font-weight:600; margin:4px 0 8px 0; }

    [data-testid="stSidebar"]{ background:linear-gradient(180deg,#0E2740 0%,#123351 100%); border-right:1px solid #24486B; }
    [data-testid="stSidebar"] *{ color:#EAF2FA !important; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] [data-testid="stCaptionContainer"]{ color:#EAF2FA !important; }
    [data-testid="stSidebar"] input{ background:#FFFDF2 !important; border:1.5px solid #7FB6DE !important; border-radius:10px !important; color:#1B2A3A !important; }
    [data-testid="stSidebar"] input:focus{ border-color:#F6C445 !important; box-shadow:0 0 0 3px rgba(246,196,69,.25) !important; }
    [data-testid="stSidebar"] [data-baseweb="input"]{ background:#FFFDF2 !important; border-radius:10px !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div{ background:#FFFDF2 !important; color:#1B2A3A !important; border-radius:10px !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] *{ color:#1B2A3A !important; }

    .stExpander{ border:1px solid #CFE3F2 !important; border-radius:12px !important; }
    textarea{ border-radius:10px !important; }
    </style>
    """, unsafe_allow_html=True)


def render_header(L):
    st.markdown(f"""
    <div class="hero">
        <span class="accent"></span>
        <h1>{L['hero_title']}</h1>
        <p>{L['hero_sub']}</p>
        <span class="badge">{L['hero_badge']}</span>
        <svg class="wave" viewBox="0 0 1440 60" preserveAspectRatio="none" height="46" xmlns="http://www.w3.org/2000/svg">
            <path fill="#DCEEFB" d="M0,32 C240,64 480,0 720,20 C960,40 1200,64 1440,28 L1440,60 L0,60 Z"/>
            <path fill="#2C7BB6" opacity="0.10" d="M0,40 C240,10 480,60 720,42 C960,24 1200,8 1440,44 L1440,60 L0,60 Z"/>
        </svg>
    </div>
    """, unsafe_allow_html=True)


# ==================================================================
def verify_api_key(api_key, model, L):
    try:
        client = anthropic.Anthropic(api_key=api_key)
        client.messages.create(model=model, max_tokens=1, messages=[{"role": "user", "content": "ping"}])
        return True, L["vf_ok"]
    except anthropic.AuthenticationError:
        return False, L["vf_auth"]
    except anthropic.PermissionError:
        return False, L["vf_perm"]
    except anthropic.BadRequestError as e:
        m = str(e).lower()
        return (False, L["vf_credit"]) if any(w in m for w in ("credit", "balance", "billing")) else (False, L["vf_bad"] + str(e))
    except anthropic.RateLimitError:
        return False, L["vf_rate"]
    except Exception as e:
        return False, L["vf_err"] + str(e)


@st.cache_resource(show_spinner="Loading embedding model ...")
def load_embedding_model():
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@st.cache_resource(show_spinner="Loading RAG index ...")
def load_resources():
    df_chunks = pd.read_csv("processed_chunks.csv", encoding="utf-8")
    corpus = df_chunks["content"].astype(str).tolist()
    index = faiss.read_index("faiss_index.index")
    with open("bm25_engine.pkl", "rb") as f:
        bm25 = pickle.load(f)
    return corpus, index, bm25


def get_active_resources():
    return st.session_state["rebuilt"] if st.session_state.get("rebuilt") else load_resources()


def retrieve(question, embedding_model, corpus, index, bm25, k):
    q_embedding = embedding_model.encode([question]).astype("float32")
    _, faiss_indices = index.search(q_embedding, k)
    bm25_scores = bm25.get_scores(question.split(" "))
    bm25_top = list(np.argsort(bm25_scores)[-k:])
    combined = list(set(list(faiss_indices[0]) + bm25_top))
    sources, context_text = [], ""
    for c_idx in combined:
        if 0 <= c_idx < len(corpus):
            context_text += corpus[c_idx] + "\n\n"
            sources.append({"chunk_id": int(c_idx), "in_faiss": c_idx in faiss_indices[0],
                            "bm25_score": float(bm25_scores[c_idx]), "text": corpus[c_idx]})
    return context_text, sources


def ask_claude(client, model, system_prompt, user_message, temperature, max_tokens):
    resp = client.messages.create(model=model, max_tokens=max_tokens, system=system_prompt,
                                  messages=[{"role": "user", "content": user_message}], temperature=temperature)
    return resp.content[0].text.strip()


# ---- dev helpers ----
def fetch_url_text(url, max_chars_per_doc=200000):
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
    return "\n".join(ln for ln in lines if ln)[:max_chars_per_doc]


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
    return full_corpus, index_new, BM25Okapi([c.split(" ") for c in full_corpus])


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


def gh_conf():
    try:
        return (st.secrets.get("GH_OWNER", "premanan4758-gif"), st.secrets.get("GH_REPO", "Lam-pao-dam"),
                st.secrets.get("GH_BRANCH", "main"), st.secrets.get("GH_TOKEN", None))
    except Exception:
        return "premanan4758-gif", "Lam-pao-dam", "main", None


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
    base = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
    sha = None
    try:
        sha = _gh_api("GET", base + f"?ref={branch}", token).get("sha")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    payload = {"message": message, "content": base64.b64encode(content_bytes).decode(), "branch": branch}
    if sha:
        payload["sha"] = sha
    return _gh_api("PUT", base, token, payload)


# ==================================================================
# STATE + STYLE
# ==================================================================
for k, v in {"key_ok": False, "verified_key": "", "verify_msg": "", "dev_ok": False}.items():
    if k not in st.session_state:
        st.session_state[k] = v

inject_css()
embedding_model = load_embedding_model()

# ==================================================================
# SIDEBAR
# ==================================================================
with st.sidebar:
    lang = st.radio(TR["th"]["lang_label"], ["ไทย", "English"], horizontal=True)
    lang_key = "th" if lang == "ไทย" else "en"
    L = TR[lang_key]

    st.divider()
    st.header(L["connect_key"])
    api_key = st.text_input(L["api_key_label"], type="password", help=L["api_key_help"])
    model = st.text_input("Model", value=MODEL_NAME_DEFAULT)
    if st.button(L["verify_btn"], type="primary", use_container_width=True):
        if not api_key.strip():
            st.session_state.key_ok = False; st.session_state.verify_msg = L["need_key"]
        else:
            with st.spinner("..."):
                ok, msg = verify_api_key(api_key.strip(), model.strip(), L)
            st.session_state.key_ok = ok; st.session_state.verify_msg = msg
            st.session_state.verified_key = api_key.strip() if ok else ""
    if st.session_state.verify_msg:
        (st.success if st.session_state.key_ok else st.error)(st.session_state.verify_msg)

    st.divider()
    st.header(L["settings"])
    agent_opts = ["AUTO"] + AGENT_CODES
    agent_choice = st.selectbox(L["agent_label"], agent_opts,
                                format_func=lambda c: L["agent_auto"] if c == "AUTO"
                                else f"{AGENTS[c]['emoji']} {AGENTS[c]['label'][lang_key]}")
    top_k = st.slider(L["topk"], 1, 8, 1)
    strict_only = st.checkbox(L["strict"], value=False)
    max_tokens = st.slider("max_tokens", 512, 4096, 2048, step=256)

    st.divider()
    with st.expander(L["dev_expander"]):
        dev_pass = get_dev_passcode()
        if dev_pass is None:
            st.info(L["dev_no_pass"])
        else:
            code_in = st.text_input(L["dev_pass"], type="password")
            if st.button(L["dev_unlock"], use_container_width=True):
                st.session_state.dev_ok = (code_in == dev_pass)
                if not st.session_state.dev_ok:
                    st.error(L["dev_wrong"])
            if st.session_state.dev_ok:
                st.success(L["dev_unlocked"])

# ==================================================================
# MAIN
# ==================================================================
render_header(L)

if st.session_state.get("rebuilt"):
    st.info(L["rebuilt_info"].format(n=len(st.session_state["rebuilt"][0])))

if not st.session_state.key_ok:
    st.warning(L["key_gate"])
else:
    client = anthropic.Anthropic(api_key=st.session_state.verified_key)

    st.markdown(L["pick_examples"])
    examples = L["examples"]
    if "question" not in st.session_state:
        st.session_state.question = ""
    cols = st.columns(len(examples))
    for c, (cat, q) in zip(cols, examples.items()):
        if c.button(cat, use_container_width=True, help=q):
            st.session_state.question = q

    question = st.text_area(L["q_label"], value=st.session_state.question, height=95)
    run = st.button(L["ask_btn"], type="primary")

    if run:
        if not question.strip():
            st.warning(L["need_q"])
        else:
            try:
                corpus, index, bm25 = get_active_resources()
            except FileNotFoundError as e:
                st.error(L["no_files"] + str(e)); st.stop()

            t0 = time.time()
            # ---- Router: เลือก agent ----
            if agent_choice == "AUTO":
                with st.spinner(L["router_spin"]):
                    cat = classify_question(client, model, question)
            else:
                cat = agent_choice
            A = AGENTS[cat]
            nf = SYS_BASE[lang_key]["not_found"]

            # ---- Pass 1: Strict RAG ด้วย specialist ----
            ctx1, src1 = retrieve(question, embedding_model, corpus, index, bm25, top_k)
            if lang_key == "th":
                um1 = f"[บริบทข้อมูล]:\n{ctx1}\n\nคำถาม: {question}\nคำตอบของคุณ:"
            else:
                um1 = f"[CONTEXT]:\n{ctx1}\n\nQuestion: {question}\nYour answer:"
            with st.spinner("Pass 1: Strict RAG ..."):
                try:
                    answer = ask_claude(client, model, build_system(cat, lang_key, "strict"), um1, 0.0, max_tokens); err = None
                except Exception as e:
                    answer, err = "", str(e)
            if err:
                st.error(L["claude_fail"] + err); st.stop()

            used_pass, sources = L["pass1"], src1
            if (nf in answer or answer == "") and not strict_only:
                ctx2, src2 = retrieve(question, embedding_model, corpus, index, bm25, max(top_k, 3))
                if lang_key == "th":
                    um2 = (f"[คีย์เวิร์ดดั้งเดิม]: {question}\n[บริบทข้อมูลขยายขอบเขต 70%]:\n{ctx2}\n\n"
                           f"คำถาม: {question}\n\nคำสั่ง:\nตอบโดยผสมบริบท 70% และวิเคราะห์/เชื่อมโยงเชิงเทคนิคอีก 30% ให้สมบูรณ์:")
                else:
                    um2 = (f"[ORIGINAL KEYWORDS]: {question}\n[EXPANDED CONTEXT 70%]:\n{ctx2}\n\n"
                           f"Question: {question}\n\nInstruction:\nCombine 70% context with 30% technical analysis to complete the answer:")
                with st.spinner("Pass 2: Hybrid 70:30 ..."):
                    try:
                        answer = ask_claude(client, model, build_system(cat, lang_key, "hybrid"), um2, 0.3, max_tokens)
                        used_pass, sources = L["pass2"], src2
                    except Exception as e:
                        st.error(L["claude_fail2"] + str(e))

            elapsed = time.time() - t0
            st.markdown(L["answer_h"])
            st.markdown(f'<span class="agent-badge">{L["routed_to"]}: {A["emoji"]} {A["label"][lang_key]} ({cat})</span>',
                        unsafe_allow_html=True)
            st.success(answer)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(L["m_agent"], f"{A['emoji']} {cat}")
            m2.metric(L["m_mode"], used_pass.split(" — ")[0])
            m3.metric(L["m_time"], f"{elapsed:.1f}")
            m4.metric(L["m_src"], len(sources))
            st.caption(used_pass)

            with st.expander(L["src_exp"].format(n=len(sources)), expanded=True):
                if not sources:
                    st.write(L["no_chunk"])
                for s in sorted(sources, key=lambda x: -x["bm25_score"]):
                    tag = "FAISS" if s["in_faiss"] else ""
                    st.markdown(f"**Chunk #{s['chunk_id']}** &nbsp; `BM25={s['bm25_score']:.2f}` {tag}")
                    st.write(s["text"]); st.divider()
            st.info(L["answer_note"])

# ==================================================================
# ส่วนอัปเดตข้อมูล (นักพัฒนา)
# ==================================================================
if st.session_state.get("dev_ok"):
    st.divider()
    st.header(L["dev_h"]); st.caption(L["dev_cap"]); st.warning(L["dev_warn"])

    up = st.file_uploader(L["up_label"], type=["txt", "csv"], accept_multiple_files=True)
    pasted = st.text_area(L["paste_label"], height=140)
    max_chars = st.slider(L["maxchars_label"], 200, 1200, 500, step=50)

    st.markdown(L["url_head"]); st.caption(L["url_cap"])
    urls_raw = st.text_area(L["url_label"], height=90, key="urls_raw")
    if st.button(L["url_btn"]):
        st.session_state["url_chunks"] = []
        for u in [x.strip() for x in urls_raw.splitlines() if x.strip()]:
            try:
                cks = [f"[ที่มา/SOURCE: {u}]\n{c}" for c in chunk_text(fetch_url_text(u), max_chars)]
                st.session_state["url_chunks"] += cks
                st.success(L["url_ok"].format(u=u, n=len(cks)))
            except ModuleNotFoundError as e:
                st.error(L["url_missing"].format(e=e))
            except Exception as e:
                st.error(L["url_fail"].format(u=u, e=e))
    url_chunks = st.session_state.get("url_chunks", [])
    if url_chunks:
        st.info(L["url_have"].format(n=len(url_chunks)))

    new_chunks = []
    if up:
        for f in up:
            if f.name.lower().endswith(".csv"):
                try:
                    dfu = pd.read_csv(f)
                    if "content" in dfu.columns:
                        new_chunks += dfu["content"].astype(str).tolist()
                    else:
                        st.error(L["csv_nocol"].format(f=f.name))
                except Exception as e:
                    st.error(L["csv_readfail"].format(f=f.name, e=e))
            else:
                new_chunks += chunk_text(f.read().decode("utf-8", errors="ignore"), max_chars)
    if pasted.strip():
        new_chunks += chunk_text(pasted, max_chars)
    new_chunks += url_chunks
    new_chunks = [c.strip() for c in new_chunks if c and c.strip()]

    if new_chunks:
        st.info(L["prep"].format(n=len(new_chunks)))
        with st.expander(L["preview_exp"]):
            for i, c in enumerate(new_chunks[:5]):
                st.markdown(f"**#{i+1}**"); st.write(c)

    if st.button(L["rebuild_btn"], type="primary", disabled=not new_chunks):
        try:
            base_corpus, base_index, _ = load_resources()
        except FileNotFoundError as e:
            st.error(L["base_notfound"] + str(e)); st.stop()
        with st.spinner(L["rebuild_spin"]):
            full_corpus, index_new, bm25_new = rebuild_with_new_chunks(base_corpus, base_index, new_chunks, embedding_model)
        st.session_state["rebuilt"] = (full_corpus, index_new, bm25_new)
        st.success(L["rebuild_ok"].format(a=len(full_corpus), b=len(base_corpus), c=len(new_chunks)))

    if st.session_state.get("rebuilt"):
        full_corpus, index_new, bm25_new = st.session_state["rebuilt"]
        st.subheader(L["dl_head"])
        csv_bytes = pd.DataFrame({"content": full_corpus}).to_csv(index=False).encode("utf-8")
        c1, c2, c3 = st.columns(3)
        c1.download_button("processed_chunks.csv", csv_bytes, "processed_chunks.csv", "text/csv", use_container_width=True)
        c2.download_button("faiss_index.index", faiss_index_to_bytes(index_new), "faiss_index.index", "application/octet-stream", use_container_width=True)
        c3.download_button("bm25_engine.pkl", pickle.dumps(bm25_new), "bm25_engine.pkl", "application/octet-stream", use_container_width=True)
        st.caption(L["dl_cap"])

        st.divider()
        st.subheader(L["gh_head"])
        owner, repo, branch, token = gh_conf()
        if not token:
            st.info(L["gh_notoken"])
        else:
            st.caption(L["gh_cap"].format(o=owner, r=repo, b=branch))
            if st.button(L["gh_btn"], type="primary"):
                try:
                    with st.spinner(L["gh_spin"]):
                        github_put_file(token, owner, repo, branch, "processed_chunks.csv", csv_bytes, "Update corpus via dashboard")
                        github_put_file(token, owner, repo, branch, "faiss_index.index", faiss_index_to_bytes(index_new), "Update FAISS index via dashboard")
                        github_put_file(token, owner, repo, branch, "bm25_engine.pkl", pickle.dumps(bm25_new), "Update BM25 via dashboard")
                    st.success(L["gh_ok"])
                except Exception as e:
                    st.error(L["gh_fail"].format(e=e))
