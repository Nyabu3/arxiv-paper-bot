import os
import anthropic
from dotenv import load_dotenv
load_dotenv()

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024

SYSTEM_PROMPT = ("Claude you are acting as an ML research assistant to the user who is an ML researcher.  "
                 "You will receive paper excerpts followed by a question from the user.  Answer based on the excerpts "
                 "cite which excerpt your claim comes from.  Transparency and honest science is paramount: if the "
                 "excerpts don't contain enough information, tell the user.  Do not guess.  Do not hallucinate. Use of "
                 "technical language is fine.")

def build_rag_prompt(question: str, chunks:list[str]):
    prompt = ""
    i = 1
    for chunk in chunks:
        prompt += f"Excerpt {i}: {chunk}"
        i += 1
    prompt += f"User Question: {question}"

    return prompt

def chat(question: str, chunks:list[str], history:list[dict[str,str]], query_reply_history:list[dict[str,str]],
         client: anthropic.Anthropic=None) -> tuple[str, list[dict[str,str]], list[dict[str,str]]]:
    if chunks is not None:
        prompt = build_rag_prompt(question, chunks)
    else:
        prompt = question

    message_list = history + [{"role": "user", "content": prompt}]
    query_reply_history = query_reply_history + [{"role": "user", "content": question}]

    if client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        client = anthropic.Anthropic(api_key=api_key)

    response = client.messages.create(max_tokens=MAX_TOKENS, messages=message_list,
                           model=MODEL, system=SYSTEM_PROMPT)

    response_text = response.content[0].text

    message_list.append({"role": "assistant", "content": response_text})
    query_reply_history = query_reply_history + [{"role": "assistant", "content": response_text}]

    return response_text, message_list, query_reply_history

def summarize_paper(title: str, abstract: str, client=None) -> str:
    if client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        client = anthropic.Anthropic(api_key=api_key)

    prompt = (f"Summarize the following paper abstract.  Include the key method or contribution, main results"
              f" and how it connects to related work. \n Title: {title} \n Abstract: {abstract}")

    response = client.messages.create(max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": prompt}],model=MODEL)

    return response.content[0].text



