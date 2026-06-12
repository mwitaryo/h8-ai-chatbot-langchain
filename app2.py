# streamlit run <filename>
# python -m streamlit run <filename>

import streamlit as st
import os
import getpass
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

st.title("My ChatBot")
st.markdown("demo chatbot")

if "api_key" not in st.session_state:
  st.session_state["api_key"] = ''

# is_clicked = st.button("Click me!")
# if is_clicked:
#   st.markdown("Hello!")

# col1, col2 = st.columns([3,4])

# with col1:
#   button1 = st.button("Button 1")
# with col2:
#   button2 = st.button("Button 2")

# api_key = ''
st.session_state["api_key"] == ''

is_api_key_empty = st.session_state["api_key"] == ""

if (is_api_key_empty):
  input_api_key = st.text_input("API Key", type="password")
  submit_key = st.button("Submit")

  if (submit_key):
    st.session_state["api_key"] = input_api_key
  if (st.session_state['api_key'] != ''):
    st.rerun()
  st.stop()

os.environ['GROQ_API_KEY']= st.session_state["api_key"]

client = ChatGroq(model='meta-llama/llama-4-scout-17b-16e-instruct')


st.markdown("Let's chat!")

if "chat_history" not in st.session_state:
  st.session_state["chat_history"] = [
    SystemMessage("You're a comedian")
  ]

chat_history = st.session_state["chat_history"]

for chat in chat_history:
  if type(chat) is HumanMessage:
    role = "human"
  elif type(chat) is SystemMessage:
    continue
  else:
    role = "ai"
  with st.chat_message(role):
    st.markdown(chat.content)

user_input = st.chat_input("Chat here")

if not user_input:
  st.stop()

st.session_state["chat_history"].append(HumanMessage(user_input))

with st.chat_message("human"):
  st.markdown(st.session_state["chat_history"][-1].content)

response = client.invoke(st.session_state["chat_history"])

st.session_state["chat_history"].append(response)
st.rerun()