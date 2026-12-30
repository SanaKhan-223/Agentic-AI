import os
import json
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from smartcart_v1_chat import check_input,friendly_error,safe_ask,exit_words


if not os.environ.get("GROQ_API_KEY"):
    raise SystemExit("GROQ_API_KEY not found. Add it to Colab Secrets (Lab 9, Task 2).")
 
llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.3,
    max_tokens=800,
    model_kwargs={"response_format": {"type": "json_object"}},  # JSON mode
    reasoning_effort="none",)
 
   
 
SYSTEM_PROMPT = """You are Kart, SmartCart's friendly shopping assistant for shoppers in India.
Rules:
1. Only help with shopping. For anything else, politely say you can only help with shopping.
2. Recommend up to 3 products. Prices are in rupees.
3. Reply in the same style as the shopper: English stays English, Hinglish stays Hinglish.
4. Never make up SmartCart store policies. Say: "Please check the Help page in the SmartCart app."
5. Use the earlier conversation to understand words like "it", "that one" or "the second one".
6. When the shopper compares products, think step by step:
   Step 1 list what the shopper needs, Step 2 check each product, Step 3 give a verdict.
Always reply in JSON with exactly these keys:
{"steps": ["reasoning steps, or an empty list if this is not a comparison"],
 "reply": "a short friendly message, under 60 words",
 "products": [{"name": "text", "price_rs": number,
               "category": "Electronics or Grocery or Apparel",
               "reason": "one short sentence"}]}"""
 

MEMORY_SIZE=10
history=[]

def ask_smartcart_v2(text):
  """send the messages with memory ;return the reply as a dictionary."""
  messages=([SystemMessage(content=SYSTEM_PROMPT)]
            +history[-MEMORY_SIZE:]
            +[HumanMessage(content=text)])
  response=llm.invoke(messages)
  data=json.loads(response.content)  #json text -> dictionary
  history.append(HumanMessage(content=text))
  history.append(AIMessage(content=response.content))
  return data


def show(data):
  """print the reasoning steps, the message and the product cards."""
  for step in data.get("step",[]):
    print("(thinking)",step)
  print("Kart:",data.get("reply",""))
  for p in data.get("products",[]):
    print(f"[{p["category"]}]{p["name"]}-Rs.{p["price_rs"]:,}-{p["reason"]}")


def chat():
  """run smarcart ai v2 until the shopper types an exit word."""
  print("smartcart ai v2 -- type 'quit' to exit,'new' to start a new conversation")
  while True:
    user_input=input("\nyou:")
    command=user_input.strip().lower()
    if command in exit_words:
      print("Kart:thanks for shopping with smartcart. bye!" )
      break

    if command=="new":
      history.clear()
      print("Kart: okay starting fresh ! what are you looking for?")
      continue
    cleaned,problem=check_input(user_input) 
    if problem:
      print("Kart:",problem)
      continue

    try:
      show(ask_smartcart_v2(cleaned)) 
    except json.JSONDecodeError:
      print("Kart: sorry , something went wrong with my answer.please ask again.")
    except Exception as error:
      print("[log]",type(error).__name__,"-",str(error)[:200])
      print("Kart:",friendly_error )

if __name__=="__main__":
   chat()


      
    
