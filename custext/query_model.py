import logging
import time
import tqdm
import requests
import openai
from openai import OpenAI
import os
import pandas as pd
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()

enquiry_api_key = os.getenv("Enquiry_model_api_key")
enquiry_url = os.getenv("Enquiry_model_url")
enquiry_name = os.getenv("Enquiry_model_name")
test_api_key = os.getenv("Test_model_api_key")
test_url = os.getenv("Test_model_url")
test_name = os.getenv("Test_model_name")

client = OpenAI(
    api_key=enquiry_api_key,
    base_url=enquiry_url
)
client2 = OpenAI(
    api_key=test_api_key,
    base_url=test_url
)


def init_chat(system_prompt="You are a helpful assistant."):
    return [{"role": "system", "content": system_prompt}]


def GR_AND_MR_prompt(protected_query) -> str:
    return f""""
    Can you answer this question for me?
    If there is a definitive answer, return a final conclusive sentence; if there is no definitive answer, return a final analytical conclusion.
    Question: {protected_query}
    """


def CHARP_prompt(protected_query, knowledge) -> str:
    return f""""
    Answer the question based on the provided knowledge. 
    If the knowledge allows for a definitive conclusion, give a final conclusive sentence.
    If the knowledge does not provide a definitive answer, give a final analytical conclusion.
    Knowledge: {knowledge}
    Question: {protected_query}
    """


def make_test_prompt(current_query, correct_answer, context_history, query_response) -> str:
    return f"""
    You are a semantic consistency evaluation expert. 
    Please determine whether the model-generated answer is semantically equivalent to the correct answer for the given question.
    
    Question: {current_query}
    Correct Answer: {correct_answer}
    Generated Answer: {query_response}
    
    If they are semantically equivalent, return 1. If they are not equivalent, return 0.
    Return only 0 or 1.
    """


def query_model_with_history(history, user_input, model, temperature=1.0):
    try:
        history.append({"role": "user", "content": user_input})

        response = client.chat.completions.create(
            model=model,
            messages=history,
            temperature=temperature,
            max_tokens=1024
        )

        assistant_reply = response.choices[0].message.content.strip()

        history.append({"role": "assistant", "content": assistant_reply})
        return history, assistant_reply

    except Exception as e:
        logging.warning(f"请求出错: {e}")
        return history, None


def test_model(user_input, model, temperature=1.0):
    try:
        response = client2.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "you are a helpful assistant."},
                {"role": "user", "content": user_input}
            ],
            temperature=temperature,
            max_tokens=1024
        )

        assistant_reply = response.choices[0].message.content.strip()

        return assistant_reply

    except Exception as e:
        logging.warning(f"请求出错: {e}")
        return None


def query_model(protected_query, current_query, correct_answer, chat_history, context_history=None, task=""):
    global query_prompt
    query_prompt = ""
    if task == "GR" or task == "MR":
        query_prompt = GR_AND_MR_prompt(protected_query)

    if task == "charp":
        query_prompt = CHARP_prompt(protected_query, context_history)

    chat_history, query_response = query_model_with_history(chat_history, query_prompt, enquiry_name)

    test_prompt = make_test_prompt(current_query, correct_answer, context_history, query_response)
    test_response = test_model(test_prompt, test_name)
    try:
        if test_response.strip() == "1" or test_response.strip() == "0":
            return chat_history, test_response
    except Exception as e:
        logging.warning(f"返回内容不符合预期,内容为:{test_response}")
        return chat_history, None
