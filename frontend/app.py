import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860").rstrip("/")
st.set_page_config(page_title="AuroraStay Policy Desk", page_icon="??", layout="centered")
st.title("AuroraStay Policy Desk")
st.caption("Search the internal hotel policy library and review the evidence behind each answer.")

with st.sidebar:
    st.header("Answer settings")
    k = st.slider("Policy passages", 1, 8, 3)
    temperature = st.slider("Generation temperature", 0.0, 0.5, 0.0, 0.1)
    max_tokens = st.slider("Answer token limit", 128, 768, 512, 64)

mode = st.radio("Show", ["Answer", "Answer with sources"], horizontal=True)
query = st.text_area("Guest or staff question", placeholder="For example: What is the pet fee and are there restrictions?")
if st.button("Find policy answer", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("Enter a question to search the policy library.")
    else:
        endpoint = "/v1/answer" if mode == "Answer" else "/v1/answer_with_relevant_chunks"
        payload = {"query": query.strip(), "k": k, "temperature": temperature, "top_p": 1.0, "max_tokens": max_tokens}
        try:
            with st.spinner("Searching policies and drafting an evidence-based response?"):
                response = requests.post(BACKEND_URL + endpoint, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            st.subheader("Suggested response")
            st.write(result["answer"])
            if mode == "Answer with sources":
                st.subheader("Retrieved policy passages")
                for number, chunk in enumerate(result.get("relevant_chunks", []), 1):
                    with st.expander(f"Passage {number}"):
                        st.write(chunk)
        except requests.RequestException as exc:
            st.error(f"The policy service could not complete the request: {exc}")
