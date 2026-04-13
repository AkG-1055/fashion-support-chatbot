import pickle
import random
import streamlit as st

st.set_page_config(page_title="Fashion Support Chatbot", layout="centered")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0b1020 0%, #111827 45%, #1e293b 100%);
        color: white;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 0.4rem;
    }
    .hero-desc {
        color: #cbd5e1;
        margin-bottom: 1rem;
    }
    .chat-user {
        background: rgba(59, 130, 246, 0.18);
        padding: 12px 14px;
        border-radius: 14px;
        margin: 8px 0;
        color: #e0f2fe;
        border: 1px solid rgba(96, 165, 250, 0.18);
    }
    .chat-bot {
        background: rgba(255, 255, 255, 0.08);
        padding: 12px 14px;
        border-radius: 14px;
        margin: 8px 0 14px 0;
        color: #f8fafc;
        border: 1px solid rgba(255,255,255,0.10);
    }
    .pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.12);
        color: #dbeafe;
        font-size: 0.85rem;
        margin-top: 6px;
    }
</style>
""", unsafe_allow_html=True)

# Load model
with open("chatbot_model.pkl", "rb") as f:
    data = pickle.load(f)

model = data["model"]
vectorizer = data["vectorizer"]
intents = data["intents"]

def predict_intent(user_input, threshold=0.18):
    X = vectorizer.transform([user_input])

    probs = model.predict_proba(X)[0]
    max_prob = probs.max()
    predicted_tag = model.classes_[probs.argmax()]

    if max_prob < threshold:
        return {
            "tag": "fallback",
            "confidence": float(max_prob),
            "response": "I'm not fully sure what you mean. You can ask about orders, returns, delivery, payments, product availability, or account help."
        }

    for intent in intents:
        if intent["tag"] == predicted_tag:
            return {
                "tag": predicted_tag,
                "confidence": float(max_prob),
                "response": random.choice(intent["responses"])
            }

    return {
        "tag": "fallback",
        "confidence": float(max_prob),
        "response": "Sorry, I didn't understand that."
    }

st.markdown('<div class="hero-title">Fashion Support Chatbot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-desc">Ask about orders, returns, delivery, payments, account help, and more.</div>',
    unsafe_allow_html=True
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "sender": "bot",
            "text": "Hello! How can I help you today?",
            "intent": None,
            "confidence": None
        }
    ]

def add_user_message(text):
    st.session_state.messages.append({
        "sender": "user",
        "text": text,
        "intent": None,
        "confidence": None
    })

def add_bot_message(text, intent=None, confidence=None):
    st.session_state.messages.append({
        "sender": "bot",
        "text": text,
        "intent": intent,
        "confidence": confidence
    })

for msg in st.session_state.messages:
    if msg["sender"] == "user":
        st.markdown(f'<div class="chat-user"><b>You:</b> {msg["text"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bot"><b>Bot:</b> {msg["text"]}</div>', unsafe_allow_html=True)
        if msg["intent"] is not None and msg["confidence"] is not None:
            st.markdown(
                f'<div class="pill">Intent: {msg["intent"]} | Confidence: {msg["confidence"]:.2f}</div>',
                unsafe_allow_html=True
            )

st.subheader("Quick Actions")

q1, q2, q3, q4, q5 = st.columns(5)

quick_action = None
with q1:
    if st.button("Track Order"):
        quick_action = "Where is my order?"
with q2:
    if st.button("Return Item"):
        quick_action = "How do I return an item?"
with q3:
    if st.button("Delivery Time"):
        quick_action = "How long does delivery take?"
with q4:
    if st.button("Payment Methods"):
        quick_action = "What payment methods do you accept?"
with q5:
    if st.button("Account Help"):
        quick_action = "I forgot my password"

if quick_action:
    add_user_message(quick_action)
    result = predict_intent(quick_action)
    add_bot_message(result["response"], result["tag"], result["confidence"])
    st.rerun()

user_input = st.text_input("Type your message")

col1, col2 = st.columns([1, 1])

with col1:
    send_clicked = st.button("Send")

with col2:
    clear_clicked = st.button("Clear Chat")

if clear_clicked:
    st.session_state.messages = [
        {
            "sender": "bot",
            "text": "Hello! How can I help you today?",
            "intent": None,
            "confidence": None
        }
    ]
    st.rerun()

if send_clicked and user_input.strip():
    add_user_message(user_input)
    result = predict_intent(user_input)
    add_bot_message(result["response"], result["tag"], result["confidence"])
    st.rerun()