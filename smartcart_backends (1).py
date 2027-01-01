
import os 
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

cloud_MODEL="qwen/qwen3.8-27b"
LOCAL_MODEL="qwen2.5:3b"

def get_llm(backend="cloud"): # defualt argument
  """return the chat model for 'cloud'(groqcloud) or 'local'(ollama)"""
  if backend=="local":
    return ChatOllama(
    model=LOCAL_MODEL,temperature=0.3,
    num_predicts=800,
    format="json",)  # json mode in ollama

  if backend=="cloud":
     if not os.environ("GROQ_API_KEY"):
       raise SystemExit("GROQ_API_KEY not found. add it to colab Secrets (lab9,task2).")
       return ChatGroq(
        model=cloud_MODEL,
        temperature=0.3,
        max_tokens=800,
        model_kwargs={"response_format":{"type":"json_object"}}, #json mode on
        reasoning_effort="none",
  )  
  raise ValueError(f"unknown backend'{backend}.use 'cloud ' or 'local'.")
