import os 
from langchain_groq import ChatGroq 
from langchain_core.messages import HumanMessage 
 
# 1. Authentication: stop early with a clear message if the key is missing 
if not os.environ.get("GROQ_API_KEY"): 
    raise SystemExit("GROQ_API_KEY not found. Add it to Colab Secrets (Lab 9, Task 2).") 
 
# 2. Model: created once, reused for every request 
llm = ChatGroq( 
    model="qwen/qwen3.8-27b", 
    temperature=0.7, 
    max_tokens=300, 
    model_kwargs={"top_p": 0.95}, 
    reasoning_effort="none", ) 
 
def ask_smartcart(shopper_request): 
    """Send one shopping request and return the AIMessage.""" 
    prompt = ( 
        "You are SmartCart's shopping assistant. Recommend 3 products " 
        "for the request below, one line each, with an approximate " 
        f"price in rupees.\nRequest: {shopper_request}" ) 
    request = [HumanMessage(content=prompt)]   # 3. Request structure 
    return llm.invoke(request)                 # 4. Single API call 
 
if __name__ == "__main__": 
    shopper_request = input("What are you shopping for? ") 
    response = ask_smartcart(shopper_request) 
  
    usage = response.usage_metadata 
    print("\n" + response.content) 
    print(f"\n[model: {response.response_metadata['model_name']}" 
          f" | tokens in: {usage['input_tokens']}" 
          f" | out: {usage['output_tokens']}" 
          f" | finish: {response.response_metadata['finish_reason']}]") 
