import streamlit as st
import requests
import json

# ---- Streamlit page setup ----
st.set_page_config(page_title="Ollama Chatbot", layout="wide")
st.title("💬 Local LLaMA Chatbot (Ollama)")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---- Display previous messages ----
for msg in st.session_state.messages:
    role = "🧑‍💻 You" if msg["role"] == "user" else "🤖 Bot"
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---- Input box ----
prompt = st.chat_input("Type your question...")

if prompt:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # Display bot reply box
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        # ---- Send request to Ollama API ----
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": True
        }

        # Streaming response
        with requests.post(url, json=payload, stream=True) as r:
            for line in r.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("response", "")
                    full_response += token
                    placeholder.write(full_response)

        # Add final bot response to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})
