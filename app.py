import asyncio
import io
import json
import os
import re
import tempfile
import edge_tts
import streamlit as st
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

st.set_page_config(page_title="AI Bilingual Speaking Coach", page_icon="🗣️", layout="wide")

defaults = {
    "messages": [],
    "vocab_list": [],
    "scores": [],
    "hint_text": "",
    "last_audio_id": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

VOICE_MAP = {
    ("English", "Female"): "en-IN-NeerjaNeural",
    ("English", "Male"): "en-IN-PrabhatNeural",
    ("Hindi", "Female"): "hi-IN-SwaraNeural",
    ("Hindi", "Male"): "hi-IN-MadhurNeural",
}

def format_rate(speed: float) -> str:
    pct = int(round((speed - 1.0) * 100))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"

async def _synthesize(text: str, voice: str, rate: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    buf.seek(0)
    return buf.read()

def text_to_speech(text: str, lang: str, gender: str, speed: float) -> bytes:
    clean = re.sub(r"[*#`>-]", "", text).strip()
    voice = VOICE_MAP.get((lang, gender), "en-IN-NeerjaNeural")
    return asyncio.run(_synthesize(clean, voice, format_rate(speed)))

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("<h2 style='text-align:center;'>🗣️ Nova Speaking Coach</h2>", unsafe_allow_html=True)

    # Live Fluency Scorecard
    if st.session_state.scores:
        avg_score = round(sum(st.session_state.scores) / len(st.session_state.scores), 1)
        st.metric(label="🏆 Session Fluency Score", value=f"{avg_score} / 10", delta=f"Last: {st.session_state.scores[-1]}/10")
    else:
        st.info("🎤 Speak or type to see your Fluency Score!")

    st.divider()
    practice_lang = st.selectbox("🎯 Language to Practice:", ["English", "Hindi"])
    explain_lang = st.selectbox("💡 Explain Corrections In:", ["Hindi & English (Bilingual)", "Simple English", "Hindi"])
    scenario = st.selectbox(
        "🎭 Practice Scenario:",
        [
            "Casual Daily Conversation",
            "Job Interview Practice",
            "Office & Client Meeting",
            "Restaurant, Travel & Shopping",
            "Public Speaking & Confidence"
        ]
    )
    tutor_gender = st.radio("🎙️ Tutor Voice:", ["Female", "Male"], horizontal=True)
    voice_speed = st.select_slider(
        "🎚️ Speaking Speed:",
        options=[0.8, 0.9, 1.0, 1.15],
        value=0.9,
        format_func=lambda x: f"{x}x"
    )

    st.divider()
    if st.button("🔄 Reset Session", use_container_width=True):
        for k, v in defaults.items():
            st.session_state[k] = [] if isinstance(v, list) else (None if v is None else "")
        st.rerun()

# --- HEADER ---
st.markdown(
    f"""
    <div style="background: linear-gradient(135deg, #0D9488 0%, #2563EB 100%);
                padding: 20px 25px; border-radius: 14px; color: white; margin-bottom: 18px;">
        <h1 style="margin:0; font-size: 1.9rem;">🗣️ Bilingual Spoken {practice_lang} Coach</h1>
        <p style="margin:6px 0 0 0; opacity: 0.95;">
            🎤 Speak or type • 📊 Get Fluency Scores • 🔊 Hear corrected pronunciation • 📖 Build your vocabulary
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

tab_chat, tab_vocab = st.tabs([f"💬 Speaking Practice", f"📖 My Vocabulary ({len(st.session_state.vocab_list)})"])
with tab_chat:
    if not st.session_state.messages:
        st.info(f"👋 Ready to practice **{practice_lang}** ({scenario})! Let your tutor start or speak/type first.")
        if st.button("▶️ Start Session (Tutor Speaks First)", type="primary"):
            with st.spinner("🎙️ Tutor is preparing greeting..."):
                init_prompt = (
                    f"You are a friendly spoken {practice_lang} tutor. Start a roleplay for '{scenario}'. "
                    f"Greet the student in {practice_lang} and ask 1 simple opening question. "
                    f"Return ONLY valid JSON with keys: 'tip' (short welcome tip in {explain_lang}) and "
                    f"'reply' (greeting + question in {practice_lang})."
                )
                res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=init_prompt)
                data = json.loads(re.sub(r"```json|```", "", res.text).strip())
                audio = text_to_speech(data["reply"], practice_lang, tutor_gender, voice_speed)
                st.session_state.messages.append({
                    "role": "assistant",
                    "reply": data["reply"],
                    "tip": data["tip"],
                    "audio": audio
                })
                st.rerun()

    for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            with st.chat_message("user", avatar="🧑‍🎓"):
                col_txt, col_sc = st.columns([4, 1])
                col_txt.markdown(f"**You:** {msg['text']}")
                if msg.get("score"):
                    col_sc.metric("Score", f"{msg['score']}/10")

                if msg.get("corrected") and msg["corrected"].lower().strip() != msg["text"].lower().strip():
                    st.success(f"✅ **Better Phrasing:** {msg['corrected']}")
                    if msg.get("corrected_audio"):
                        st.caption("🔊 Listen to correct pronunciation:")
                        st.audio(msg["corrected_audio"], format="audio/mp3")
                if msg.get("tip"):
                    st.caption(f"💡 **Coach Tip:** {msg['tip']}")
        else:
            with st.chat_message("assistant", avatar="🗣️"):
                st.markdown(msg["reply"])
                if msg.get("tip") and idx == 0:
                    st.caption(f"💡 {msg['tip']}")
                if msg.get("audio"):
                    is_latest = (idx == len(st.session_state.messages) - 1)
                    st.audio(msg["audio"], format="audio/mp3", autoplay=is_latest)

    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        if st.button("🆘 Stuck? Give Me 2 Sample Replies"):
            with st.spinner("💡 Generating hints..."):
                last_q = st.session_state.messages[-1]["reply"]
                hint_prompt = (
                    f"The tutor just asked: '{last_q}'. Give 2 simple, natural sample replies in {practice_lang} "
                    f"with their meaning in {explain_lang} so the student can read one aloud."
                )
                hint_res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=hint_prompt)
                st.session_state.hint_text = hint_res.text

        if st.session_state.hint_text:
            st.warning(st.session_state.hint_text)

    st.divider()
    col_mic, col_text = st.columns([1, 2])
    with col_mic:
        recorded_audio = st.audio_input("🎤 Speak your reply")
    with col_text:
        typed_text = st.chat_input(f"✍️ Or type in {practice_lang} / Hinglish...")

    user_input_ready = False
    audio_identifier = None

    if recorded_audio is not None:
        audio_identifier = f"{recorded_audio.name}_{recorded_audio.size}"
        if audio_identifier != st.session_state.last_audio_id:
            st.session_state.last_audio_id = audio_identifier
            user_input_ready = True
    elif typed_text:
        user_input_ready = True

    if user_input_ready:
        st.session_state.hint_text = ""
        with st.spinner("🎧 Analyzing grammar, scoring fluency & preparing voice reply..."):
            recent_history = "\n".join(
                [f"Student: {m['text']}" if m["role"] == "user" else f"Tutor: {m['reply']}" for m in st.session_state.messages[-6:]]
            )
            tutor_instruction = (
                f"You are a warm spoken {practice_lang} coach helping an Indian learner practice '{scenario}'. "
                f"1. Transcribe/read what the student said (even if mixed Hindi/Hinglish/English). "
                f"2. Give a natural, polite corrected version in {practice_lang} in 'corrected'. "
                f"3. Rate their fluency & grammar from 1 to 10 (integer) in 'score'. "
                f"4. Give a concise 1-2 sentence tip in {explain_lang} in 'tip'. "
                f"5. Extract 1 useful word or phrase from 'corrected' that the student should learn, with its meaning in {explain_lang}, inside 'vocab' as {{\"word\": \"...\", \"meaning\": \"...\"}}. "
                f"6. Continue the conversation naturally in {practice_lang} in 'reply' (2-3 sentences max, ending with a question). "
                f"Return ONLY valid JSON with keys: 'what_user_said', 'corrected', 'score', 'tip', 'vocab', 'reply'. No markdown.\n\n"
                f"Conversation:\n{recent_history}"
            )

            tmp_audio_path = None
            try:
                if recorded_audio is not None and audio_identifier:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                        tmp.write(recorded_audio.read())
                        tmp_audio_path = tmp.name
                    uploaded_voice = client.files.upload(file=tmp_audio_path)
                    gemini_contents = [uploaded_voice, tutor_instruction]
                else:
                    gemini_contents = [f"{tutor_instruction}\n\nStudent typed: {typed_text}"]

                response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=gemini_contents)
                parsed = json.loads(re.sub(r"```json|```", "", response.text).strip())

                spoken_text = parsed.get("what_user_said") or typed_text or "(Voice message)"
                corrected_text = parsed.get("corrected", "")
                score_val = int(parsed.get("score", 7))
                coach_tip = parsed.get("tip", "")
                tutor_reply = parsed.get("reply", "")
                vocab_item = parsed.get("vocab", {})

                st.session_state.scores.append(score_val)
                if vocab_item and vocab_item.get("word"):
                    existing_words = {v["word"].lower() for v in st.session_state.vocab_list}
                    if vocab_item["word"].lower() not in existing_words:
                        st.session_state.vocab_list.append(vocab_item)

                corrected_audio = text_to_speech(corrected_text, practice_lang, tutor_gender, voice_speed) if corrected_text else None
                reply_audio = text_to_speech(tutor_reply, practice_lang, tutor_gender, voice_speed)

                st.session_state.messages.append({
                    "role": "user",
                    "text": spoken_text,
                    "corrected": corrected_text,
                    "corrected_audio": corrected_audio,
                    "score": score_val,
                    "tip": coach_tip
                })
                st.session_state.messages.append({
                    "role": "assistant",
                    "reply": tutor_reply,
                    "audio": reply_audio
                })
                st.rerun()

            except Exception as e:
                st.error(f"Error: {e}")
            finally:
                if tmp_audio_path and os.path.exists(tmp_audio_path):
                    os.remove(tmp_audio_path)

with tab_vocab:
    st.subheader("📖 Your Saved Words & Phrases")
    if not st.session_state.vocab_list:
        st.info("New vocabulary words from your speaking sessions will automatically appear here!")
    else:
        for idx, item in enumerate(st.session_state.vocab_list):
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"### {item.get('word', '')}")
                c1.write(item.get("meaning", ""))
                if c2.button("🔊 Pronounce", key=f"vocab_btn_{idx}"):
                    v_audio = text_to_speech(item.get("word", ""), practice_lang, tutor_gender, voice_speed)
                    st.audio(v_audio, format="audio/mp3", autoplay=True)
