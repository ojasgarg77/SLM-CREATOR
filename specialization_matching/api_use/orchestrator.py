import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import random
import time
from pydantic import BaseModel,Field
from typing import List,Union,Literal
import sys
from pathlib import Path

from config import PROVIDER_CONFIG


def verify_environment():
    if not Path(".env").is_file():
        print("ENV FILE IS NOT FOUND.\nPLEASE CREATE ONE BASED ON INSTRUCTIONS GIVEN IN READ ME.\nEXITING THIS FILE--")
        sys.exit(1)
    load_dotenv()

def get_api_provider():
    while True:
        provider=input("""CHOOSE YOUR AI MODEL-
            1. Openrouter (Recommended)
            2. Nvidia       
            """).strip()
        provider=MODEL_TO_CATEOGRY.get(provider,provider.capitalize())
        if provider in PROVIDER_CONFIG:
            break
        print("Not a valid option, try again")

    tried=set()
    while True:
        tried.add(provider)
        chosen_base_url,env_key,cateogry,improver,global_fallback,alt_name=PROVIDER_CONFIG[provider]
        chosen_api_key=os.getenv(env_key)
        if chosen_api_key:
            return provider,chosen_base_url,chosen_api_key,improver,cateogry,global_fallback

        print(f"\nNO {env_key.replace('_',' ')} FOUND. MODEL WILL BE UNABLE TO ANSWER.\n")
        print("NOTE THAT WITHOUT NVIDIA API KEY OR OPENROUTER API KEY THE SCRIPT WILL NOT WORK\n")
        if alt_name in tried:
            print(f"{alt_name.upper()} API KEY IS ALSO MISSING. EXITING THE FILE--")
            sys.exit(1)
        while True:
            fallback_q=input(f"DO YOU WANT TO FALLBACK TO {alt_name} FOR ANSWERING? (Y/N)").lower().strip()
            if fallback_q in ("y","yes"):
                provider=alt_name
                break
            elif fallback_q in ("n","no"):
                print("EXITING THE FILE--")
                sys.exit(1 if provider=="Openrouter" else None)
            print("Invalid input.Please enter 'y' or 'n'\n")


def generate_assistant_response(chosen_category:List[str],global_fallback:List[str],base_url:str,api_key:str,conversation_history:List[tuple],full_history:List[tuple],conversation_questions:List[str],previous_question:str,token_used:int,history_points:int,start:float):
    res=try_model_pool(chosen_category,base_url,api_key,conversation_history,full_history,conversation_questions,previous_question,token_used,history_points,start,is_fallback=False)
    if not res[0]:
        print("ALL MODELS FROM THE DESIGNATED CATEOGRY FAILED. SWITCHING TO GLOBAL FALLBACK POOL OF MODELS.")
        res=try_model_pool(global_fallback,base_url,api_key,conversation_history,full_history,conversation_questions,previous_question,token_used,history_points,start,is_fallback=True)
    return res

