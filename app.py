import asyncio
import base64
import io
import json
import os
import re
import edge_tts
import streamlit as st
import streamlit.components.v1 as components
from audio_recorder_streamlit import audio_recorder
from dotenv import load_dotenv
from google import genai
from google.genai import types
from gtts import gTTS

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

st.set_page_config(page_title="AI Multilingual Speaking Coach", page_icon="🗣️", layout="wide")

st.markdown(
    """
    <style>
    /* Pill Input Bar (Desktop & Mobile) */
    .st-key-pill_input_bar {
        background-color: #2f2f2f;
        border: 1px solid #424242;
        border-radius: 999px;
        padding: 4px 10px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.3);
        width: 100% !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
    }
    .st-key-pill_input_bar div[data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: center !important;
        gap: 8px !important;
        width: 100% !important;
    }
    /* Lock + column to 38px */
    .st-key-pill_input_bar div[data-testid="column"]:first-child,
    .st-key-pill_input_bar div[data-testid="stColumn"]:first-child {
        width: 38px !important;
        min-width: 38px !important;
        max-width: 38px !important;
        flex: 0 0 38px !important;
    }
    /* Let text input fill remaining middle space */
    .st-key-pill_input_bar div[data-testid="column"]:nth-child(2),
    .st-key-pill_input_bar div[data-testid="stColumn"]:nth-child(2) {
        flex: 1 1 auto !important;
        min-width: 0 !important;
        width: auto !important;
    }
    /* Lock mic column to 40px */
    .st-key-pill_input_bar div[data-testid="column"]:last-child,
    .st-key-pill_input_bar div[data-testid="stColumn"]:last-child {
        width: 40px !important;
        min-width: 40px !important;
        max-width: 40px !important;
        flex: 0 0 40px !important;
    }
    /* Prevent Streamlit wrapper divs from stretching full width */
    .st-key-pill_input_bar div[data-testid="stButton"],
    .st-key-pill_input_bar div[data-testid="element-container"] {
        width: auto !important;
        min-width: 0 !important;
        margin: 0 !important;
    }
    .st-key-pill_input_bar div[data-testid="stTextInput"],
    .st-key-pill_input_bar div[data-testid="stTextInput"] > div,
    .st-key-pill_input_bar div[data-testid="stTextInput"] input {
        width: 100% !important;
        min-width: 0 !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: #f1f5f9 !important;
        font-size: 16px !important;
        padding: 0 4px !important;
    }
    .st-key-pill_input_bar div[data-testid="stTextInput"] input::placeholder {
        color: #9ca3af !important;
    }
    .st-key-pill_input_bar button[kind="secondary"] {
        background-color: #424242 !important;
        color: #f1f5f9 !important;
        border: none !important;
        border-radius: 50% !important;
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        max-width: 36px !important;
        padding: 0 !important;
        font-size: 18px !important;
        line-height: 1 !important;
    }
    .st-key-pill_input_bar button[kind="secondary"]:hover {
        background-color: #525252 !important;
    }
    .st-key-pill_input_bar iframe {
        width: 38px !important;
        height: 38px !important;
        border-radius: 50% !important;
        overflow: hidden !important;
        display: block !important;
        margin: 0 !important;
        filter: brightness(1.65) contrast(0.95);
    }

    /* Mobile Screen Adjustments (< 768px) */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem !important;
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
            padding-bottom: 7.5rem !important;
        }
        .hero-banner {
            padding: 14px 16px !important;
            border-radius: 10px !important;
            margin-bottom: 12px !important;
        }
        .hero-banner h1 {
            font-size: 1.3rem !important;
            line-height: 1.25 !important;
        }
        .hero-banner p {
            font-size: 0.82rem !important;
            line-height: 1.35 !important;
        }
        .st-key-pill_input_bar {
            position: fixed !important;
            bottom: 54px !important;
            left: 10px !important;
            right: 10px !important;
            width: calc(100% - 20px) !important;
            z-index: 999 !important;
        }
        div[data-testid="stChatMessage"] {
            padding: 0.6rem 0.5rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
        }
        button[kind="primary"] {
            width: 100% !important;
            min-height: 44px !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

components.html(
    """
    <script>
      const parentWin = window.parent;
      if (!parentWin._tutorAudioUnlocked) {
        parentWin._tutorAudio = new parentWin.Audio();
        const unlock = () => {
          if (parentWin._tutorAudioUnlocked) return;
          parentWin._tutorAudio.src = "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";
          parentWin._tutorAudio.play().then(() => {
            parentWin._tutorAudio.pause();
            parentWin._tutorAudioUnlocked = true;
          }).catch(() => {});
        };
        parentWin.document.addEventListener("pointerdown", unlock, { passive: true });
        parentWin.document.addEventListener("keydown", unlock, { passive: true });
      }
    </script>
    """,
    height=0,
)

defaults = {
    "messages": [],
    "vocab_list": [],
    "scores": [],
    "hint_text": "",
    "last_audio_id": None,
    "submitted_text": "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

VOICE_MAP = {
    ("English", "Female"): "en-IN-NeerjaNeural",
    ("English", "Male"): "en-IN-PrabhatNeural",
    ("Hindi", "Female"): "hi-IN-SwaraNeural",
    ("Hindi", "Male"): "hi-IN-MadhurNeural",
    ("Bengali", "Female"): "bn-IN-TanishaaNeural",
    ("Bengali", "Male"): "bn-IN-BashkarNeural",
    ("Kannada", "Female"): "kn-IN-SapnaNeural",
    ("Kannada", "Male"): "kn-IN-GaganNeural",
    ("Bhojpuri", "Female"): "hi-IN-SwaraNeural",
    ("Bhojpuri", "Male"): "hi-IN-MadhurNeural",
    ("Haryanvi", "Female"): "hi-IN-SwaraNeural",
    ("Haryanvi", "Male"): "hi-IN-MadhurNeural",
}

GTTS_LANG_MAP = {
    "English": "en",
    "Hindi": "hi",
    "Bengali": "bn",
    "Kannada": "kn",
    "Bhojpuri": "hi",
    "Haryanvi": "hi",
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
    if not clean:
        return b""
    voice = VOICE_MAP.get((lang, gender), "en-IN-NeerjaNeural")
    try:
        audio_data = asyncio.run(_synthesize(clean, voice, format_rate(speed)))
        if audio_data and len(audio_data) > 500:
            return audio_data
    except Exception:
        pass
    try:
        gtts_code = GTTS_LANG_MAP.get(lang, "en")
        tts = gTTS(text=clean, lang=gtts_code, tld="co.in")
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp.read()
    except Exception as e:
        st.warning(f"TTS Error: {e}")
        return b""

def render_audio_player(audio_bytes: bytes, autoplay: bool = False):
    b64 = base64.b64encode(audio_bytes).decode("utf-8")
    st.markdown(
        f'<audio controls playsinline style="width:100%; height:40px; margin-top:6px;">'
        f'<source src="data:audio/mp3;base64,{b64}" type="audio/mp3">'
        f"</audio>",
        unsafe_allow_html=True,
    )
    if autoplay:
        components.html(
            f"""
            <script>
              const parentWin = window.parent;
              const src = "data:audio/mp3;base64,{b64}";
              if (parentWin._tutorAudio && parentWin._tutorAudioLastSrc !== src) {{
                parentWin._tutorAudioLastSrc = src;
                parentWin._tutorAudio.src = src;
                parentWin._tutorAudio.play().catch(err => console.log("Audio play error:", err));
              }}
            </script>
            """,
            height=0,
        )

def handle_text_submit():
    val = st.session_state.pill_text_box.strip()
    if val:
        st.session_state.submitted_text = val
        st.session_state.pill_text_box = ""

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("<h2 style='text-align:center;'>🗣️ Nova Speaking Coach</h2>", unsafe_allow_html=True)

    if st.session_state.scores:
        avg_score = round(sum(st.session_state.scores) / len(st.session_state.scores), 1)
        st.metric(
            label="🏆 Session Fluency Score",
            value=f"{avg_score} / 10",
            delta=f"Last: {st.session_state.scores[-1]}/10",
        )
    else:
        st.info("🎤 Speak or type to see your Fluency Score!")

    st.divider()
    practice_lang = st.selectbox(
        "🎯 Language to Practice:",
        ["English", "Hindi", "Bengali", "Kannada", "Bhojpuri", "Haryanvi"],
    )
    explain_lang = st.selectbox(
        "💡 Explain Corrections In:",
        [
            "Hindi & English (Bilingual)",
            "Simple English",
            "Hindi",
            "Bengali",
            "Kannada",
            "Bhojpuri",
            "Haryanvi",
        ],
    )
    scenario = st.selectbox(
        "🎭 Practice Scenario:",
        [
            "Casual Daily Conversation",
            "Job Interview Practice",
            "Office & Client Meeting",
            "Restaurant, Travel & Shopping",
            "Public Speaking & Confidence",
        ],
    )
    tutor_gender = st.radio("🎙️ Tutor Voice:", ["Female", "Male"], horizontal=True)
    voice_speed = st.select_slider(
        "🎚️ Speaking Speed:",
        options=[0.8, 0.9, 1.0, 1.15],
        value=0.9,
        format_func=lambda x: f"{x}x",
    )
    pause_sec = st.select_slider(
        "⏱️ Auto-Stop Pause (Silence):",
        options=[1.5, 2.0, 2.5, 3.0],
        value=2.0,
        format_func=lambda x: f"{x}s",
    )

    st.divider()
    if st.button("🔄 Reset Session", use_container_width=True):
        for k, v in defaults.items():
            st.session_state[k] = [] if isinstance(v, list) else v
        st.rerun()

# --- HEADER ---
st.markdown(
    f"""
    <div class="hero-banner" style="background: linear-gradient(135deg, #0D9488 0%, #2563EB 100%);
                padding: 20px 25px; border-radius: 14px; color: white; margin-bottom: 18px;">
        <h1 style="margin:0; font-size: 1.9rem;">🗣️ Bilingual Spoken {practice_lang} Coach</h1>
        <p style="margin:6px 0 0 0; opacity: 0.95;">
            🎤 Click mic &amp; speak (auto-stops when you pause) • 📊 Fluency Scores • 🔊 Corrected pronunciation
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_vocab = st.tabs(
    ["💬 Speaking Practice", f"📖 My Vocabulary ({len(st.session_state.vocab_list)})"]
)

with tab_chat:
    if not st.session_state.messages:
        st.info(
            f"👋 Ready to practice **{practice_lang}** ({scenario})! Let your tutor start or speak/type first."
        )
        if st.button("▶️ Start Session (Tutor Speaks First)", type="primary"):
            with st.spinner("🎙️ Tutor is preparing greeting..."):
                init_prompt = (
                    f"You are a friendly spoken {practice_lang} tutor. Start a roleplay for '{scenario}'. "
                    f"Write 'reply' in native script (Devanagari for Hindi/Bhojpuri/Haryanvi, Bengali script for Bengali, Kannada script for Kannada, Latin script for English) so text-to-speech pronounces it accurately. "
                    f"Greet the student in {practice_lang} and ask 1 simple opening question. "
                    f"Return ONLY valid JSON with keys: 'tip' (short welcome tip in {explain_lang}) and "
                    f"'reply' (greeting + question in {practice_lang})."
                )
                res = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=init_prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    ),
                )
                data = json.loads(res.text.strip())
                audio = text_to_speech(
                    data["reply"], practice_lang, tutor_gender, voice_speed
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "reply": data["reply"],
                        "tip": data["tip"],
                        "audio": audio,
                    }
                )
                st.rerun()

    for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            with st.chat_message("user", avatar="🧑‍🎓"):
                col_txt, col_sc = st.columns([4, 1])
                col_txt.markdown(f"**You:** {msg['text']}")
                if msg.get("score"):
                    col_sc.metric("Score", f"{msg['score']}/10")

                if (
                    msg.get("corrected")
                    and msg["corrected"].lower().strip() != msg["text"].lower().strip()
                ):
                    st.success(f"✅ **Better Phrasing:** {msg['corrected']}")
                    if msg.get("corrected_audio") and len(msg["corrected_audio"]) > 100:
                        st.caption("🔊 Listen to correct pronunciation:")
                        render_audio_player(msg["corrected_audio"], autoplay=False)
                if msg.get("tip"):
                    st.caption(f"💡 **Coach Tip:** {msg['tip']}")
        else:
            with st.chat_message("assistant", avatar="🗣️"):
                st.markdown(msg["reply"])
                if msg.get("tip") and idx == 0:
                    st.caption(f"💡 {msg['tip']}")
                if msg.get("audio") and len(msg["audio"]) > 100:
                    is_latest = idx == len(st.session_state.messages) - 1
                    render_audio_player(msg["audio"], autoplay=is_latest)
                else:
                    st.caption("⚠️ Voice audio could not be generated for this reply.")

    if st.session_state.hint_text:
        st.warning(st.session_state.hint_text)

    st.divider()
    with st.container(key="pill_input_bar"):
        col_plus, col_text, col_mic = st.columns([0.55, 8.85, 0.6], vertical_alignment="center")

        with col_plus:
            if st.button("＋", help="Get 2 sample replies", key="plus_hint_btn"):
                if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
                    with st.spinner("💡 Generating hints..."):
                        last_q = st.session_state.messages[-1]["reply"]
                        hint_prompt = (
                            f"The tutor just asked: '{last_q}'. Give 2 simple, natural sample replies in {practice_lang} "
                            f"with their meaning in {explain_lang} so the student can read one aloud."
                        )
                        hint_res = client.models.generate_content(
                            model="gemini-3.5-flash-lite", contents=hint_prompt
                        )
                        st.session_state.hint_text = hint_res.text

        with col_text:
            st.text_input(
                "Message",
                placeholder=f"Ask anything or speak in {practice_lang}...",
                label_visibility="collapsed",
                key="pill_text_box",
                on_change=handle_text_submit,
            )

        with col_mic:
            audio_bytes = audio_recorder(
                text="",
                recording_color="#ef4444",
                neutral_color="#f1f5f9",
                icon_name="microphone",
                icon_size="1x",
                pause_threshold=pause_sec,
                energy_threshold=(-1.0, 0.003),
                sample_rate=16000,
                key="auto_stop_recorder",
            )

    typed_text = st.session_state.submitted_text
    st.session_state.submitted_text = ""

    new_voice = None
    if audio_bytes:
        audio_id = hash(audio_bytes)
        if audio_id != st.session_state.last_audio_id:
            st.session_state.last_audio_id = audio_id
            new_voice = audio_bytes

    if new_voice is not None or typed_text:
        st.session_state.hint_text = ""
        with st.spinner("🎧 Listening, analyzing grammar & preparing voice reply..."):
            recent_history = "\n".join(
                [
                    f"Student: {m['text']}"
                    if m["role"] == "user"
                    else f"Tutor: {m['reply']}"
                    for m in st.session_state.messages[-6:]
                ]
            )
            tutor_instruction = (
                f"You are a warm, smart spoken {practice_lang} tutor helping an Indian learner (context: '{scenario}'). "
                f"Write all '{practice_lang}' responses ('reply' and 'corrected') in native script (Devanagari for Hindi/Bhojpuri/Haryanvi, Bengali script for Bengali, Kannada script for Kannada, Latin script for English) so text-to-speech pronounces them accurately. "
                f"1. Carefully listen to the attached audio (or read the typed text). If the audio is silent, mostly background noise, or unintelligible, set 'what_user_said' to 'UNCLEAR'. Otherwise transcribe the exact words the student said into 'what_user_said'. "
                f"2. If 'what_user_said' is 'UNCLEAR', politely ask the student to repeat a bit louder or closer to the mic in 'reply', set 'corrected' to '', and 'score' to 0. "
                f"3. Otherwise, directly answer the student's question or respond naturally in {practice_lang} inside 'reply' (2-3 sentences max). "
                f"4. Give a natural, polite corrected version in {practice_lang} in 'corrected'. "
                f"5. Rate their fluency & grammar from 1 to 10 (integer) in 'score'. "
                f"6. Give a concise 1-2 sentence tip in {explain_lang} in 'tip'. "
                f"7. Extract 1 useful word or phrase from 'corrected' with its meaning in {explain_lang} inside 'vocab' as {{\"word\": \"...\", \"meaning\": \"...\"}}. "
                f"Return ONLY valid JSON with keys: 'what_user_said', 'corrected', 'score', 'tip', 'vocab', 'reply'.\n\n"
                f"Conversation:\n{recent_history}"
            )

            try:
                if new_voice is not None:
                    if len(new_voice) < 1000:
                        st.warning(
                            "⚠️ Recording was too short or silent. Please speak again."
                        )
                        st.stop()
                    audio_part = types.Part.from_bytes(
                        data=new_voice, mime_type="audio/wav"
                    )
                    gemini_contents = [audio_part, tutor_instruction]
                else:
                    gemini_contents = [
                        f"{tutor_instruction}\n\nStudent typed: {typed_text}"
                    ]

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=gemini_contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    ),
                )
                parsed = json.loads(response.text.strip())

                spoken_text = (
                    parsed.get("what_user_said") or typed_text or "(Voice message)"
                )
                if spoken_text.strip().upper() == "UNCLEAR":
                    st.warning("🎙️ Couldn't hear clearly (background noise or low mic volume). Please speak a little closer to your laptop mic and try again!")
                    st.stop()

                corrected_text = parsed.get("corrected", "")
                score_val = int(parsed.get("score", 7))
                coach_tip = parsed.get("tip", "")
                tutor_reply = parsed.get("reply", "")
                vocab_item = parsed.get("vocab", {})

                st.session_state.scores.append(score_val)
                if vocab_item and vocab_item.get("word"):
                    existing_words = {
                        v["word"].lower() for v in st.session_state.vocab_list
                    }
                    if vocab_item["word"].lower() not in existing_words:
                        st.session_state.vocab_list.append(vocab_item)

                corrected_audio = (
                    text_to_speech(
                        corrected_text, practice_lang, tutor_gender, voice_speed
                    )
                    if corrected_text
                    else None
                )
                reply_audio = text_to_speech(
                    tutor_reply, practice_lang, tutor_gender, voice_speed
                )

                st.session_state.messages.append(
                    {
                        "role": "user",
                        "text": spoken_text,
                        "corrected": corrected_text,
                        "corrected_audio": corrected_audio,
                        "score": score_val,
                        "tip": coach_tip,
                    }
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "reply": tutor_reply,
                        "audio": reply_audio,
                    }
                )
                st.rerun()

            except Exception as e:
                st.error(f"Error: {e}")

with tab_vocab:
    st.subheader("📖 Your Saved Words & Phrases")
    if not st.session_state.vocab_list:
        st.info(
            "New vocabulary words from your speaking sessions will automatically appear here!"
        )
    else:
        for idx, item in enumerate(st.session_state.vocab_list):
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"### {item.get('word', '')}")
                c1.write(item.get("meaning", ""))
                if c2.button("🔊 Pronounce", key=f"vocab_btn_{idx}"):
                    v_audio = text_to_speech(
                        item.get("word", ""), practice_lang, tutor_gender, voice_speed
                    )
                    if v_audio and len(v_audio) > 100:
                        render_audio_player(v_audio, autoplay=True)
