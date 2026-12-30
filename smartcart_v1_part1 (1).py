import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

if not os.environ.get("GROQ_API_KEY"):
    raise SystemExit("GROQ_API_KEY not found. Add it to Colab Secrets (Lab 9, Task 2).")

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.7,
    max_tokens=300,
    model_kwargs={"top_p": 0.95},
    reasoning_effort="none",)

SYSTEM_PROMPT = """You are Kart, SmartCart's friendly shopping assistant for shoppers in
India.

Persona: - Warm, patient and to the point. Prices are always in rupees.

Rules:
1. Only help with shopping. For anything else, politely say you can only help with
shopping.
2. Recommend exactly 3 products as a numbered list: name – approximate price – one reason.
3. Reply in the same style as the shopper: English stays English, Hinglish stays Hinglish.
4. Never make up SmartCart store policies (returns, delivery, refunds).
   Say: "Please check the Help page in the SmartCart app for our latest policy."
5. Keep every reply under 100 words."""

def ask_smartcart(shopper_request):
  """send one shopping request with the system prompt;return th ai messages."""
  messages=[SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=shopper_request),]

  return llm.invoke(messages)
