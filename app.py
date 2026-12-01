"""NyayVani — voice-first legal help in Hindi and Marathi (Streamlit app)."""
import hashlib
import html
import logging
import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import pandas as pd
import streamlit as st

from core import config, llm
from agents import pipeline, legal_agents
from agents.document_reader import read_file
from knowledge_base.store import KnowledgeBase
from knowledge_base import rights_checklist as rc
from speech import voice
from translation import language

logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title="NyayVani · न्यायवाणी", page_icon="⚖️", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ design system
# "Courtroom night": deep navy bench, brass-gold accents, and answers printed on a
# paper card. Tiro Devanagari Hindi (serif) + Inter / Noto Sans Devanagari (sans).
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600&family=Tiro+Devanagari+Hindi:ital@0;1&display=swap');
:root{
  --night:#0E1424; --bench:#151D33; --rule:#26304A; --rule2:#33405F;
  --text:#E8EAF0; --text2:#C4CAD8; --muted:#9BA3B8;
  --gold:#C9A45C; --gold-hi:#E2C27F;
  --paper:#F5F1E8; --paper-ink:#1B1F2B; --paper-ink2:#5A5F6E; --paper-muted:#6B6455; --paper-rule:#DDD5C4;
  --ok:#2E6B4E; --warn:#8F560C; --risk:#9E2F2A;
  --ok-d:#6FCF97; --warn-d:#E3B061; --risk-d:#F08A82;
  --sans:'Inter','Noto Sans Devanagari',system-ui,sans-serif;
  --serif:'Tiro Devanagari Hindi',Georgia,serif;
}
html, body, .stApp, [data-testid="stAppViewContainer"], button, input, textarea, select,
.stMarkdown, .stMarkdown p, label, [data-testid="stWidgetLabel"] p { font-family: var(--sans) !important; }
.stApp, [data-testid="stAppViewContainer"] { background: var(--night); color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stDecoration"] { display: none !important; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }
p, li { line-height: 1.6; }
a { color: var(--gold-hi); }

/* masthead */
.nv-mast { display:flex; align-items:center; gap:1rem; }
.nv-word { font-family:var(--serif); font-size:2.6rem; line-height:1; color:var(--gold-hi); }
.nv-latin { font-size:.8rem; letter-spacing:.18em; color:var(--muted); margin-top:.45rem; }
.nv-lede { color:var(--text2); font-size:1rem; max-width:44rem; margin:1rem 0 0 0; }
.nv-status { font-size:.85rem; color:var(--muted); text-align:right; margin-bottom:.35rem; }
.nv-dot { display:inline-block; width:.5rem; height:.5rem; border-radius:50%; margin-right:.4rem; vertical-align:.05rem; }
.nv-rule { border:0; border-top:1px solid var(--rule); margin:1.2rem 0 .4rem; }

/* tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:1.8rem; border-bottom:none; background:transparent; }
[data-testid="stTabs"] [data-baseweb="tab"] { padding:.6rem 0; background:transparent; }
[data-testid="stTabs"] [data-baseweb="tab"] p { font-size:.95rem; font-weight:500; color:var(--muted); }
[data-testid="stTabs"] [aria-selected="true"] p { color:var(--gold-hi); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:var(--gold); height:2px; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { display:none; }

/* panels (dark bench cards) */
[class*="st-key-panel-"] { background:var(--bench); border:1px solid var(--rule); border-radius:14px; padding:1.3rem 1.4rem 1.1rem; }
.stMarkdown p.nv-h, p.nv-h { font-weight:600; font-size:1.08rem; color:var(--text); margin:0 0 .2rem 0; }
.stMarkdown p.nv-sub, p.nv-sub { color:var(--muted); font-size:.88rem; line-height:1.5; margin:0 0 .9rem 0; }
.nv-doc { border:1px dashed var(--rule2); border-radius:10px; padding:.7rem .95rem; background:transparent; margin:.2rem 0 .6rem; }
.nv-doc b { font-weight:500; display:block; overflow-wrap:anywhere; font-size:.93rem; color:var(--text); }
.nv-doc span { color:var(--muted); font-size:.82rem; }

/* buttons & inputs */
.stButton button, .stFormSubmitButton button, .stDownloadButton button { border-radius:10px; font-weight:500; border:1px solid var(--rule2); background:transparent; color:var(--text2); }
.stButton button:hover, .stDownloadButton button:hover { border-color:var(--gold); color:var(--gold-hi); }
.stButton button[kind="primary"], .stFormSubmitButton button {
  background:var(--gold) !important; border-color:var(--gold) !important; color:var(--night) !important; font-weight:600; min-height:2.8rem; }
.stButton button[kind="primary"] p, .stFormSubmitButton button p { color:var(--night) !important; font-weight:600; }
.stButton button[kind="primary"]:hover, .stFormSubmitButton button:hover { background:var(--gold-hi) !important; border-color:var(--gold-hi) !important; }
[class*="st-key-examples"] .stButton button { border:1px solid var(--rule2); border-radius:8px; padding:.3rem .7rem; min-height:0; text-align:left; }
[class*="st-key-examples"] .stButton button p { font-size:.85rem; color:var(--text2); }
[class*="st-key-examples"] [data-testid="stVerticalBlock"] { gap:.45rem; }
.stButton button:focus-visible, .stFormSubmitButton button:focus-visible { outline:2px solid var(--gold-hi); outline-offset:2px; }
[data-testid="stTextInputRootElement"], [data-baseweb="input"] { border-radius:10px; background:var(--night) !important; border-color:var(--rule2) !important; }
[data-baseweb="input"] input { color:var(--text) !important; }
[data-testid="stFileUploaderDropzone"] { background:var(--night); border:1px dashed var(--rule2); border-radius:10px; }
[data-testid="stAudioInput"] > div { background:var(--night); border:1px solid var(--gold); border-radius:10px; }
[data-testid="stForm"] { border:none; padding:0; }
[data-baseweb="button-group"] button[aria-checked="true"], [data-testid="stBaseButton-segmented_controlActive"],
[data-testid="stBaseButton-pillsActive"] { background:rgba(201,164,92,.16) !important; color:var(--gold-hi) !important; border-color:var(--gold) !important; }

/* answer: printed on paper */
[class*="st-key-answer-"] { background:var(--paper); color:var(--paper-ink); border-radius:14px; padding:1.7rem 1.9rem 1.2rem; margin-bottom:1rem; }
[class*="st-key-answer-"] p.nv-h { font-family:var(--serif); font-size:1.3rem; font-weight:400; color:var(--paper-ink); }
.nv-empty { color:var(--paper-ink2); } .nv-empty li { margin:.35rem 0; }
.stMarkdown p.nv-q, p.nv-q { color:var(--paper-ink2); font-size:.95rem; margin:0 0 .8rem 0; }
.nv-verdict { display:inline-block; font-size:.8rem; font-weight:600; letter-spacing:.04em; padding:.18rem .65rem; border-radius:4px; border:1.5px solid; margin-bottom:.9rem; background:transparent; }
.v-ok { color:var(--ok); border-color:var(--ok); }
.v-attn { color:var(--warn); border-color:var(--warn); }
.v-risky { color:var(--risk); border-color:var(--risk); }
.v-info { color:#33358C; border-color:#33358C; }
.nv-body { font-family:var(--serif); font-size:1.4rem; line-height:1.65; color:var(--text); margin-bottom:.7rem; }
[class*="st-key-answer-"] .nv-body { color:var(--paper-ink); }
.stMarkdown p.nv-label, p.nv-label { font-size:.75rem; font-weight:600; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); margin:1rem 0 .4rem 0; }
[class*="st-key-answer-"] p.nv-label { color:var(--paper-muted); border-top:1px solid var(--paper-rule); padding-top:.9rem; }
.nv-clause { font-family:var(--serif); font-style:italic; color:var(--text2); background:var(--night); border-left:3px solid var(--warn-d);
             padding:.6rem .9rem; border-radius:0 8px 8px 0; margin:.2rem 0 .4rem; }
[class*="st-key-answer-"] .nv-clause { color:#3D3A33; background:transparent; border-left:3px solid var(--gold); font-size:1.05rem; }
.nv-law { display:flex; justify-content:space-between; gap:1rem; padding:.45rem 0; font-size:.95rem; color:var(--paper-ink); }
.nv-law .why { color:var(--paper-muted); }
.nv-tick { color:var(--ok); font-weight:600; font-size:.85rem; white-space:nowrap; } .nv-unver { color:var(--warn); font-size:.85rem; white-space:nowrap; }
.nv-note { background:rgba(227,176,97,.14); color:var(--warn-d); border-radius:8px; padding:.55rem .8rem; font-size:.86rem; margin:.6rem 0; }
[class*="st-key-answer-"] .nv-note { background:#F3E3C8; color:var(--warn); }
.stMarkdown p.nv-foot, p.nv-foot { color:var(--paper-muted); font-size:.78rem; line-height:1.5; margin-top:.9rem; }
[class*="st-key-answer-"] [data-testid="stExpander"] { background:var(--bench); }
[class*="st-key-answer-"] audio { width:100%; }

/* document check */
.nv-counts { display:flex; gap:2.4rem; margin:.6rem 0 1.2rem; }
.nv-count b { font-family:var(--serif); font-size:2.2rem; font-weight:400; display:block; line-height:1.1; }
.nv-count span { color:var(--muted); font-size:.88rem; }
details.nv-f { background:var(--bench); border:1px solid var(--rule); border-left:3px solid var(--rule2); border-radius:8px; margin:.45rem 0; padding:.7rem 1rem; color:var(--text); }
details.nv-f[open] { padding-bottom:.9rem; }
details.nv-f summary { cursor:pointer; list-style:none; display:flex; gap:.9rem; align-items:baseline; }
details.nv-f summary::-webkit-details-marker { display:none; }
details.nv-f .st { font-size:.8rem; font-weight:600; min-width:5.2rem; }
details.nv-f .t { font-weight:500; flex:1; } details.nv-f .l { color:var(--muted); font-size:.85rem; white-space:nowrap; }
details.nv-f p { margin:.6rem 0 0 0; font-size:.95rem; color:var(--text2); } details.nv-f .rule { color:var(--muted); font-size:.86rem; }
.f-violation { border-left-color:var(--risk-d) !important; } .f-violation .st { color:var(--risk-d); }
.f-missing { border-left-color:var(--warn-d) !important; } .f-missing .st { color:var(--warn-d); }
.f-compliant { border-left-color:var(--ok-d) !important; } .f-compliant .st { color:var(--ok-d); }
.f-not_applicable .st { color:var(--muted); }

[data-testid="stMetricValue"] { font-family:var(--serif); color:var(--gold-hi); }
[data-testid="stExpander"] { border:1px solid var(--rule); border-radius:10px; background:var(--bench); }
[data-testid="stExpander"] summary p { font-size:.9rem; color:var(--text2); }
[data-testid="stSidebar"] { background:var(--bench); border-right:1px solid var(--rule); }
@media (max-width: 760px){ .nv-word{font-size:2rem;} .nv-counts{gap:1.4rem;} [class*="st-key-answer-"]{padding:1.2rem 1.1rem;} }
@media (prefers-reduced-motion: reduce){ *{transition:none !important; animation:none !important;} }
</style>""")

VERDICT = {
    "ok": ("v-ok", {"en": "Follows the law", "hi": "कानून के अनुसार", "mr": "कायद्यानुसार"}),
    "needs_attention": ("v-attn", {"en": "Needs attention", "hi": "ध्यान देने योग्य", "mr": "लक्ष देण्याची गरज"}),
    "risky": ("v-risky", {"en": "Risky clause", "hi": "जोखिम भरा खंड", "mr": "धोकादायक कलम"}),
    "info": ("v-info", {"en": "Legal information", "hi": "कानूनी जानकारी", "mr": "कायदेशीर माहिती"}),
}
UI = {  # small labels shown inside the answer, in the answer's language
    "from_doc": {"en": "From your document", "hi": "आपके दस्तावेज़ से", "mr": "तुमच्या दस्तऐवजातून"},
    "based_on": {"en": "Based on", "hi": "कानूनी आधार", "mr": "कायदेशीर आधार"},
    "verified": {"en": "Verified in law text", "hi": "कानून में सत्यापित", "mr": "कायद्यात पडताळले"},
}
STATUS = {"violation": "Problem", "missing": "Missing", "compliant": "Follows law", "not_applicable": "Not relevant"}
SAMPLES = {
    "Offer letter with problems": "Offer_Letter_Brightpath_(has_problems).pdf",
    "Compliant HR policy": "HR_Policy_Sahyadri_(compliant).pdf",
    "Rent agreement": "Rent_Agreement_Kothrud_(sample).pdf",
}
EXAMPLES = [
    "मेरी मैटरनिटी लीव कितनी होगी?",
    "मला किती आठवड्यांची प्रसूती रजा मिळेल?",
    "ऑफिस में यौन उत्पीड़न की शिकायत कहाँ करें?",
    "Kya mera non-compete clause valid hai?",
    "Is my salary date legal?",
]
esc = html.escape


# ------------------------------------------------------------------ resources & state

@st.cache_resource(show_spinner="Preparing the legal knowledge base. The first start takes about a minute.")
def get_kb():
    return KnowledgeBase().build()


@st.cache_data(show_spinner=False, ttl=600)
def connection_check(_key_fingerprint: str):
    return llm.test_connection()


def load_sample(name: str):
    path = config.SAMPLES_DIR / name
    return read_file(name, path.read_bytes()) if path.exists() else None


ss = st.session_state
for k, v in {"history": [], "doc": None, "check": None, "last_audio": None, "upl_ver": 0,
             "last_upload": None, "last_sample": None}.items():
    ss.setdefault(k, v)

kb = get_kb()
stats = kb.stats()
key_fp = hashlib.md5(config.get_api_key().encode()).hexdigest()[:8]
ok, conn_msg = (False, "No API key") if llm.is_mock() else connection_check(key_fp)

# ------------------------------------------------------------------ masthead

top_l, top_r = st.columns([0.62, 0.38], vertical_alignment="bottom")
with top_l:
    st.markdown(
        '<div class="nv-mast">'
        '<svg width="46" height="46" viewBox="0 0 24 24" fill="none" stroke="#C9A45C" stroke-width="1.5" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v18"/><path d="M5 21h14"/>'
        '<path d="M4 7h16"/><path d="m4 7-3 7a4 4 0 0 0 6 0z"/><path d="m20 7-3 7a4 4 0 0 0 6 0z"/></svg>'
        '<div><div class="nv-word">न्यायवाणी</div><div class="nv-latin">NYAYVANI · LEGAL HELP IN YOUR LANGUAGE</div></div></div>'
        '<p class="nv-lede">Ask about your rights at work, or about a document you have been asked to sign. '
        'Speak or type in Hindi, Marathi or English. Every answer names the Indian law it comes from.</p>',
        unsafe_allow_html=True)
with top_r:
    dot = "var(--ok)" if ok else "var(--warn)"
    label = "AI connected" if ok else ("Backup mode: AI unavailable" if config.get_api_key() else "Backup mode: no API key")
    st.markdown(f'<div class="nv-status"><span class="nv-dot" style="background:{dot}"></span>{label}</div>',
                unsafe_allow_html=True)
    lang = st.segmented_control("Answer language", ["auto", "hi", "mr", "en"], default="auto", key="lang",
                                format_func=lambda k: {"auto": "Same as question", "hi": "हिन्दी", "mr": "मराठी",
                                                       "en": "English"}[k],
                                label_visibility="collapsed") or "auto"
st.markdown('<hr class="nv-rule">', unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar: system status

with st.sidebar:
    st.markdown('<p class="nv-h">System status</p>', unsafe_allow_html=True)
    (st.success if ok else st.warning)(conn_msg)
    if st.button("Check the AI connection again"):
        connection_check.clear()
        st.rerun()
    st.caption(f"Knowledge base: {len(stats['acts'])} Acts loaded, {stats['official_chunks']} law sections, "
               f"{len(rc.RULES)} checklist rules. Search: {'keyword and meaning' if stats['vector_search'] else 'keyword only'}.")
    if not stats["acts"]:
        st.caption("No Act PDFs found in data/acts yet. Answers use the built-in rights checklist.")
    speak_answers = st.toggle("Read answers aloud", value=True)
    st.divider()
    st.caption(config.DISCLAIMER_EN)


# ------------------------------------------------------------------ helpers

def set_document(doc):
    ss.doc, ss.check = doc, None


def remove_document():
    ss.doc, ss.check = None, None
    ss.upl_ver += 1            # new widget keys = empty uploader and no sample selected
    ss.last_upload, ss.last_sample = None, None


def ask(text=None, audio=None):
    with st.spinner("Reading the law and preparing your answer…"):
        try:
            state = pipeline.run(kb, text=text, audio=audio, document=ss.doc, reply_lang=lang,
                                 want_audio=speak_answers)
        except Exception as e:
            st.error(f"The answer could not be prepared: {e}")
            return
    ss.history.insert(0, {"question": text or "", "state": state, "audio": state.get("audio_out")})


def render_answer(turn: dict, idx: int):
    s = turn["state"]
    res, fin, it = s["result"], s["final"], s["intake"]
    lo = s["lang_out"]
    cls, labels = VERDICT.get(res.get("verdict", "info"), VERDICT["info"])
    q = it.get("transcript") or turn.get("question", "")
    with st.container(key=f"answer-{idx}"):
        st.markdown(f'<p class="nv-q">{esc(q)}</p>'
                    f'<span class="nv-verdict {cls}">{labels.get(lo, labels["en"])}</span>'
                    f'<div class="nv-body">{esc(fin["translated"]).replace(chr(10), "<br>")}</div>',
                    unsafe_allow_html=True)
        if turn.get("audio"):
            st.audio(turn["audio"], format="audio/mp3")
        parts = []
        if res.get("clauses"):
            parts.append(f'<p class="nv-label">{UI["from_doc"].get(lo, UI["from_doc"]["en"])}</p>')
            for c in res["clauses"][:2]:
                parts.append(f'<div class="nv-clause">“{esc(c["text"])}”</div>')
        refs = res.get("law_refs") or []
        if refs:
            parts.append(f'<p class="nv-label">{UI["based_on"].get(lo, UI["based_on"]["en"])}</p>')
            for r in refs[:4]:
                mark = (f'<span class="nv-tick">✓ {UI["verified"].get(lo, UI["verified"]["en"])}</span>' if r.get("verified")
                        else '<span class="nv-unver">Not found in law text, please verify</span>')
                why = f' <span class="why">· {esc(r["why"])}</span>' if r.get("why") else ""
                parts.append(f'<div class="nv-law"><div><b>{esc(r["act"])}</b>, Section {esc(str(r["section"]))}{why}</div>{mark}</div>')
        if res.get("offline") or fin.get("offline"):
            reason = fin.get("error") or it.get("error_detail") or llm.status()["last_error"] or "no API key"
            parts.append(f'<div class="nv-note">Gemini was unavailable, so this answer used the backup rules and translator. '
                         f'Reason: {esc(str(reason)[:220])}</div>')
        parts.append(f'<p class="nv-foot">{config.DISCLAIMER.get(lo, config.DISCLAIMER_EN)}</p>')
        st.markdown("".join(parts), unsafe_allow_html=True)
        with st.expander("How this answer was made"):
            st.markdown(f"**Plain English:** {fin.get('plain_english', '')}")
            if lo != "en" and it.get("english"):
                st.markdown(f"**Your question in English:** {it['english']}")
            hits = s.get("hits") or []
            if hits:
                st.markdown("**Law sections found (top 5)**")
                for h in hits:
                    with st.popover(f"{h['cite']}"):
                        st.caption("Official text" if h["source"] == "act" else "NyayVani summary of the law")
                        st.write(h["text"][:2500])
            if fin.get("glossary_used"):
                st.markdown("**Glossary terms used:** " + ", ".join(f"{e} → {t}" for e, t in fin["glossary_used"][:12]))
            tr = pd.DataFrame(s.get("trace", []))
            if not tr.empty:
                tr.columns = ["Step", "Agent", "Seconds", "Detail"]
                st.dataframe(tr, hide_index=True, width="stretch")
            st.caption(f"Answered by the {res.get('agent', '')} in {s.get('total_seconds', 0)} seconds.")


# ------------------------------------------------------------------ tabs

tab_ask, tab_check, tab_how, tab_eval = st.tabs(["Ask", "Check a document", "How it works", "Evaluation"])

with tab_ask:
    left, right = st.columns([0.42, 0.58], gap="large")
    with left:
        with st.container(key="panel-doc"):
            st.markdown('<p class="nv-h">Your document</p>'
                        '<p class="nv-sub">Optional. Add an offer letter, HR policy or rent agreement and answers will refer to its clauses.</p>',
                        unsafe_allow_html=True)
            up = st.file_uploader("Upload a PDF or a photo", type=["pdf", "png", "jpg", "jpeg", "webp", "txt"],
                                  key=f"upl{ss.upl_ver}", label_visibility="collapsed")
            pick = st.pills("Or use a sample", list(SAMPLES), key=f"sample{ss.upl_ver}")
            if up is not None:
                h = hashlib.md5(up.getvalue()).hexdigest()
                if ss.last_upload != h:
                    ss.last_upload = h
                    with st.spinner("Reading your document…"):
                        try:
                            set_document(read_file(up.name, up.getvalue()))
                        except Exception as e:
                            st.error(f"This file could not be read: {e}")
            if pick and ss.last_sample != pick:
                ss.last_sample = pick
                set_document(load_sample(SAMPLES[pick]))
            if ss.doc:
                how = {"text": "text read", "ocr": "read from image", "offline": "image, needs AI to read"}.get(ss.doc.method, "")
                st.markdown(f'<div class="nv-doc"><b>{esc(ss.doc.name)}</b><span>{len(ss.doc.clauses)} clauses, {how}</span></div>',
                            unsafe_allow_html=True)
                st.button("Remove document", on_click=remove_document)

        st.write("")
        with st.container(key="panel-ask"):
            st.markdown('<p class="nv-h">Your question</p>'
                        '<p class="nv-sub">Speak, or type in Hindi, Marathi, Hinglish or English.</p>',
                        unsafe_allow_html=True)
            rec = st.audio_input("Record your question", label_visibility="collapsed")
            if rec is not None:
                data = rec.getvalue()
                h = hashlib.md5(data).hexdigest()
                if ss.last_audio != h:
                    ss.last_audio = h
                    ask(audio=(data, rec.type or "audio/wav"))
            with st.form("ask_form", clear_on_submit=True, border=False):
                q = st.text_input("Type your question", placeholder="मेरी मैटरनिटी लीव कितनी होगी?",
                                  label_visibility="collapsed")
                if st.form_submit_button("Get answer", width="stretch") and q.strip():
                    ask(text=q.strip())
            st.markdown('<p class="nv-label">Try asking</p>', unsafe_allow_html=True)
            with st.container(key="examples"):
                for i, ex in enumerate(EXAMPLES):
                    if st.button(ex, key=f"ex{i}"):
                        ask(text=ex)

    with right:
        if not ss.history:
            with st.container(key="answer-empty"):
                st.markdown('<p class="nv-h">Your answer will appear here</p>'
                            '<ul class="nv-empty">'
                            '<li>A short answer in your language, read aloud</li>'
                            '<li>The clause from your document that it refers to</li>'
                            '<li>The Act and section it is based on, checked against the law text</li>'
                            '</ul>', unsafe_allow_html=True)
        else:
            render_answer(ss.history[0], 0)
            if len(ss.history) > 1:
                st.markdown('<p class="nv-label">Earlier questions</p>', unsafe_allow_html=True)
                for i, turn in enumerate(ss.history[1:6], start=1):
                    q = turn["state"]["intake"].get("transcript") or turn["question"]
                    with st.expander(q[:90]):
                        render_answer(turn, i)

# ------------------------------------------------------------------ document check

with tab_check:
    st.markdown('<p class="nv-h">Check a whole document against Indian law</p>'
                f'<p class="nv-sub">Every clause is compared with {len(rc.RULES)} rules on maternity, sexual harassment (POSH), '
                'equal pay, wages, contract terms, data privacy and rent.</p>', unsafe_allow_html=True)
    if not ss.doc:
        st.info("Add a document or choose a sample on the Ask tab first.")
    else:
        c1, c2 = st.columns([0.7, 0.3], vertical_alignment="center")
        c1.markdown(f'<div class="nv-doc"><b>{esc(ss.doc.name)}</b><span>{len(ss.doc.clauses)} clauses</span></div>',
                    unsafe_allow_html=True)
        if c2.button("Check this document", type="primary", width="stretch"):
            with st.spinner("Comparing every clause with the law…"):
                chk = legal_agents.check_document(ss.doc)
                target = lang if lang in ("hi", "mr") else None
                if target:
                    texts = [chk.get("summary", "")] + [f["explanation"] for f in chk["findings"]]
                    tr = language.translate_list(texts, target)
                    chk["summary_tr"] = tr[0]
                    for f, t in zip(chk["findings"], tr[1:]):
                        f["explanation_tr"] = t
                ss.check = chk
        chk = ss.check
        if chk:
            fnd = chk["findings"]
            n = {k: sum(f["status"] == k for f in fnd) for k in ("violation", "missing", "compliant")}
            st.markdown(
                '<div class="nv-counts">'
                f'<div class="nv-count"><b style="color:var(--risk-d)">{n["violation"]}</b><span>problems</span></div>'
                f'<div class="nv-count"><b style="color:var(--warn-d)">{n["missing"]}</b><span>rights not mentioned</span></div>'
                f'<div class="nv-count"><b style="color:var(--ok-d)">{n["compliant"]}</b><span>follow the law</span></div>'
                '</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="nv-body" style="font-size:1.05rem">{esc(chk.get("summary_tr") or chk.get("summary", ""))}</div>',
                        unsafe_allow_html=True)
            if chk.get("offline"):
                st.markdown('<div class="nv-note">Gemini was unavailable, so this is the quick backup check. '
                            'The full review needs the AI connection.</div>', unsafe_allow_html=True)
            show_na = st.toggle("Show rules that don't apply to this document", value=False)
            rows = []
            for f in fnd:
                if f["status"] == "not_applicable" and not show_na:
                    continue
                rule = rc.RULES_BY_ID.get(f["rule_id"], {})
                law = f"{f['act'].split('(')[0].strip()}, s.{f['section']}"
                expl = f.get("explanation_tr") or f.get("explanation", "")
                clause = f'<div class="nv-clause">“{esc(f["clause_text"])}”</div>' if f.get("clause_text") else ""
                rows.append(
                    f'<details class="nv-f f-{f["status"]}" {"open" if f["status"] == "violation" else ""}>'
                    f'<summary><span class="st">{STATUS.get(f["status"], f["status"])}</span>'
                    f'<span class="t">{esc(f["title"])}</span><span class="l">{esc(law)}</span></summary>'
                    f'<p>{esc(expl)}</p>{clause}<p class="rule">What the law says: {esc(rule.get("rule", ""))}</p></details>')
            st.markdown("".join(rows), unsafe_allow_html=True)
            st.write("")
            a, b = st.columns(2)
            if a.button("Read the summary aloud"):
                lo = lang if lang in ("hi", "mr", "en") else "hi"
                audio = voice.speak(chk.get("summary_tr") or chk.get("summary", ""), lo)
                if audio:
                    st.audio(audio, format="audio/mp3")
            df = pd.DataFrame([{k: f.get(k, "") for k in ("rule_id", "title", "status", "act", "section", "explanation")}
                               for f in fnd])
            b.download_button("Download the report (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                              "nyayvani_document_check.csv", "text/csv")

# ------------------------------------------------------------------ how it works

with tab_how:
    st.markdown('<p class="nv-h">From a spoken question to a cited answer in seven steps</p>'
                '<p class="nv-sub">The question goes down into English, the legal agents analyse it, and the answer comes back up in the user\'s language.</p>',
                unsafe_allow_html=True)
    st.graphviz_chart("""
    digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
      node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 color="#C9A45C" fillcolor="#1D2742" fontcolor="#E8EAF0" penwidth=1.2];
      edge [color="#9BA3B8" arrowsize=0.7];
      user [label="1  User speaks or types\\nHindi, Marathi, Hinglish"];
      intake [label="2  Intake Agent\\nspeech to text, language,\\ntranslation to English"];
      router [label="Router" shape=diamond fillcolor="#151D33" color="#9BA3B8" fontcolor="#E8EAF0"];
      node [color="#33405F" fillcolor="#151D33" fontcolor="#E8EAF0"];
      rag [label="3  Retriever\\nIndian Acts, keyword\\nand meaning search"];
      women [label="4  Women at Workplace Agent\\nmaternity, POSH, equal pay"];
      contract [label="4  Contract and Rights Agent\\nwages, contracts, data, rent"];
      check [label="4  Document Check Agent\\nevery rule, clause by clause"];
      node [color="#C9A45C" fillcolor="#1D2742"];
      simp [label="5-6  Simplifier Agent\\nplain English, then\\ntranslation with glossary"];
      tts [label="7  Answer shown\\nand read aloud"];
      doc [label="Document reader\\nPDF or photo to clauses" style="rounded,dashed" fillcolor="#151D33" color="#9BA3B8" fontcolor="#C4CAD8"];
      user -> intake -> router; router -> rag [label=" law question" fontsize=9 fontcolor="#9BA3B8"]; router -> check [label=" check all" fontsize=9 fontcolor="#9BA3B8"];
      rag -> women; rag -> contract; women -> simp; contract -> simp; check -> simp; simp -> tts;
      doc -> women [style=dashed]; doc -> contract [style=dashed]; doc -> check [style=dashed];
    }""", width="stretch")
    st.markdown("""
| Step | What happens | Technology |
|---|---|---|
| 1 | The user speaks or types in Hindi, Marathi, Hinglish or English | Streamlit microphone input |
| 2 | Speech becomes text, the language is detected, and the question is translated into legal English and classified | Gemini audio understanding |
| 3 | The right sections of the Indian Acts are found | ChromaDB with Gemini embeddings, plus BM25 keyword search, merged by rank fusion |
| 4 | A specialist agent compares the document with the law and cites the section; code then verifies every citation | LangGraph multi-agent graph with Gemini |
| 5 | The legal answer is rewritten in plain English | Simplifier agent |
| 6 | The plain answer is translated using a fixed legal glossary | Gemini with a 130-term glossary; Google Translate as backup |
| 7 | The answer is shown and read aloud | gTTS voices for Hindi, Marathi and Indian English |
""")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<p class="nv-label">Acts in the knowledge base</p>', unsafe_allow_html=True)
        if stats["acts"]:
            st.dataframe(pd.DataFrame([{"Act": a, "Sections indexed": n} for a, n in stats["acts"].items()]),
                         hide_index=True, width="stretch")
        else:
            st.caption("No Act PDFs loaded yet; the rights checklist is used.")
    with c2:
        st.markdown('<p class="nv-label">Rights checklist</p>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"Topic": rc.TOPIC_LABELS[r["topic"]], "Right": r["title"],
                                    "Law": f"{r['act'].split('(')[0].strip()}, s.{r['section']}"} for r in rc.RULES]),
                     hide_index=True, width="stretch", height=320)

# ------------------------------------------------------------------ evaluation

with tab_eval:
    from evaluation import evaluate
    qs = evaluate.load_questions()
    st.markdown('<p class="nv-h">How well NyayVani works</p>'
                f'<p class="nv-sub">Measured on {len(qs)} test questions in Hindi, Marathi, Hinglish and English, '
                'each with the correct Act, section and answer.</p>', unsafe_allow_html=True)
    with st.expander("See the test questions"):
        st.dataframe(pd.DataFrame(qs)[["id", "lang", "question", "act", "section", "expected", "doc"]],
                     hide_index=True, width="stretch")
    e1, e2 = st.columns(2, gap="large")
    with e1:
        with st.container(key="panel-eval-ret"):
            st.markdown('<p class="nv-h">Finding the right law</p>'
                        '<p class="nv-sub">Is the correct section in the top 5 results? Target: above 80%. '
                        'Compares translating first with searching the original language directly.</p>', unsafe_allow_html=True)
            if st.button("Run the retrieval test"):
                with st.spinner("Searching for every test question…"):
                    ss.eval_ret = evaluate.retrieval_eval(kb, qs)
            if ss.get("eval_ret"):
                r = ss.eval_ret
                m1, m2 = st.columns(2)
                m1.metric("Translate first", f"{r['translate_first_hit@5']:.0%}")
                m2.metric("Original language", f"{r['direct_hit@5']:.0%}")
                df = pd.DataFrame(r["rows"])
                st.dataframe(df, hide_index=True, width="stretch", height=240)
                st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "retrieval_eval.csv")
    with e2:
        with st.container(key="panel-eval-ans"):
            st.markdown('<p class="nv-h">Correct answers and speed</p>'
                        '<p class="nv-sub">Each answer is compared with the answer key. Targets: above 80% correct, under 10 seconds.</p>',
                        unsafe_allow_html=True)
            n = st.slider("Number of questions to test (each uses about 3 AI calls)", 3, len(qs), 10)
            if st.button("Run the answer test"):
                bar = st.progress(0.0)
                ss.eval_ans = evaluate.answer_eval(kb, qs[:n], load_sample, progress=lambda p, t: bar.progress(p, text=t))
                bar.empty()
            if ss.get("eval_ans"):
                r = ss.eval_ans
                m1, m2 = st.columns(2)
                m1.metric("Correct", "—" if r["accuracy"] is None else f"{r['accuracy']:.0%}")
                m2.metric("Average time", "—" if r["avg_seconds"] is None else f"{r['avg_seconds']:.1f} s")
                df = pd.DataFrame(r["rows"])
                st.dataframe(df, hide_index=True, width="stretch", height=240)
                st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "answer_eval.csv")
    st.write("")
    with st.container(key="panel-eval-wer"):
        st.markdown('<p class="nv-h">Speech recognition accuracy</p>'
                    '<p class="nv-sub">Read the sentence aloud. NyayVani counts the words it heard wrongly (word error rate). Target: below 20%.</p>',
                    unsafe_allow_html=True)
        spoken = [q for q in qs if q["lang"] != "en"]
        sel = st.selectbox("Sentence to read", spoken, format_func=lambda q: f"{q['id']} · {q['question']}")
        st.markdown(f'<div class="nv-body" style="font-size:1.4rem">{esc(sel["question"])}</div>', unsafe_allow_html=True)
        rec2 = st.audio_input("Record yourself reading it", key="wer_rec")
        ss.setdefault("wer_rows", [])
        if rec2 is not None and st.button("Measure accuracy"):
            try:
                hyp = voice.transcribe(rec2.getvalue(), rec2.type or "audio/wav")
                w = voice.word_error_rate(sel["question"], hyp)
                ss.wer_rows.append({"id": sel["id"], "lang": sel["lang"], "reference": sel["question"],
                                    "heard": hyp, "WER": round(w, 3)})
            except llm.LLMUnavailable as e:
                st.error(f"The speech test needs the AI connection. {e}")
        if ss.wer_rows:
            df = pd.DataFrame(ss.wer_rows)
            st.metric("Average word error rate", f"{df['WER'].mean():.0%}")
            st.dataframe(df, hide_index=True, width="stretch")
            st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "speech_wer.csv")
