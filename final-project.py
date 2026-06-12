import streamlit as st
import os
import wikipediaapi

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

st.set_page_config(page_title="SmartStudyBot", layout="wide")

st.title("🎓 SmartStudyBot")
st.markdown("AI Learning Assistant with Wikipedia")

## scraper
import requests
from bs4 import BeautifulSoup

def scrape(url):
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")

        # remove scripts/styles
        for script in soup(["script", "style"]):
            script.decompose()

        text = soup.get_text(separator=" ")

        # clean whitespace
        return " ".join(text.split())

    except Exception as e:
        return f"Scraping error: {str(e)}"

# SESSION STATE
if "api_key" not in st.session_state:
    st.session_state.api_key = ""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage(
            content="""
You are a friendly tutor.
- Explain clearly
- Give examples
- Keep answers concise
"""
        )
    ]

if "vectorstore" not in st.session_state:
    documents = [
      scrape("https://en.wikipedia.org/wiki/Python_(programming_language)"),
      scrape("https://docs.streamlit.io/"),
      scrape("https://en.wikipedia.org/wiki/Artificial_intelligence"),
      scrape("https://en.wikipedia.org/wiki/Large_language_model"),
      scrape("https://en.wikipedia.org/wiki/Retrieval-augmented_generation"),
    ]

    splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    docs = splitter.create_documents(documents)

    embedding = HuggingFaceEmbeddings()
    st.session_state.vectorstore = FAISS.from_documents(docs, embedding)

# API KEY INPUT
if st.session_state.api_key == "":
    st.subheader("Enter GROQ API Key")

    api_input = st.text_input("API Key", type="password")

    if st.button("Submit") and api_input:
        st.session_state.api_key = api_input
        st.rerun()

    st.warning("Please enter your API key to continue.")
    st.stop()

os.environ["GROQ_API_KEY"] = st.session_state.api_key
client = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")

# WIKIPEDIA TOOL
wiki = wikipediaapi.Wikipedia(
    language="en",
    user_agent="SmartStudyBot/1.0"
)

def search_tool(query):
    page = wiki.page(query)

    if page.exists():
        return page.summary[:500]  # safe truncation
    else:
        return "No exact page found. Try rephrasing your question."

# CHAT HISTORY
for msg in st.session_state.chat_history:
    if isinstance(msg, SystemMessage):
        continue

    role = "user" if isinstance(msg, HumanMessage) else "assistant"

    with st.chat_message(role):
        st.markdown(msg.content)

# USER INPUT
user_input = st.chat_input("Ask something...")

if user_input:
    st.session_state.chat_history.append(HumanMessage(user_input))

    with st.chat_message("user"):
        st.markdown(user_input)

    # RAG PROCESS
    retrieved_docs = st.session_state.vectorstore.similarity_search(
        user_input, k=2
    )
    context = "\n".join([doc.page_content for doc in retrieved_docs])

    # TOOL (Wikipedia)
    tool_result = search_tool(user_input)

    # INTERNAL PROMPT
    augmented_prompt = f"""
Use the context below to answer the question.

Context:
{context}

Wikipedia Info:
{tool_result}

Question:
{user_input}
"""

    temp_messages = st.session_state.chat_history[:-1] + [
        HumanMessage(content=augmented_prompt)
    ]

    # LLM RESPONSE
    with st.chat_message("assistant"):
        response = client.invoke(temp_messages)
        st.markdown(response.content)

    st.session_state.chat_history.append(response)