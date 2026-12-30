from smartcart_v1 import ask_smartcart

exit_words=["quit","exit","bye"]
max_chars=500
friendly_error="sorry , i'm having trouble right now. please try again in a moment."


def check_input(text):
  """return (cleaned_text,problem).problem is ""when the input is fine."""
  cleaned=" ".join(text.split())
  if cleaned=="":
    return cleaned,"please type what you are shopping for."
  if len(cleaned)>max_chars:
    return cleaned,f"please keep your request under{max_chars} characters."
  return cleaned, ""


def safe_ask(text):
  """return the reply text ,or a friendly message if anything goes wrong."""
  try:
    response=ask_smartcart(text)
  except Exception as error:
    print("[log]",type(error).__name__,"-",str(error)[:80])
  return friendly_error

  if response.response_metadata.get("finish_reason")=="length":
    return response.content+"\n(reply was shortend.)"
  return response.content


def chat():
   """run the chatbot until the shopper types an exit word ."""
   print("smart cart ai -- type 'quit' to exit")
   while True:
    user_input=input("\nyou:")
    if user_input.strip().lower()in exit_words:
      print("smart cart ai : thanks for shopping wiht smartcart . bye!")
      break

    cleaned,problem=check_input(user_input)
    if problem:
      print("smart cart ai:",problem)
      continue      #skip the llm call
    print("smart cart ai :",safe_ask(cleaned))


if __name__=="__main__":
    chat()
