print("Hello World")

import os
import getpass
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

api_key = getpass.getpass('Input API KEY: ')
# os.environ['GEMINI_API_KEY'] =  api_key
os.environ['GROQ_API_KEY']= api_key

client = ChatGroq(model='meta-llama/llama-4-scout-17b-16e-instruct')

chat_history = [SystemMessage("You are a comedian")]

while True:
  prompt = input("User: ")
  print()
  chat_history.append(HumanMessage(prompt))
  response = client.invoke(chat_history)
  print("AI: ", response.content)
  print()




