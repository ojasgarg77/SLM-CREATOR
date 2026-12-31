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
        chosen_base_url,env_key,model_pool,alt_name=PROVIDER_CONFIG[provider]
        chosen_api_key=os.getenv(env_key)
        if chosen_api_key:
            return provider,chosen_base_url,chosen_api_key,model_pool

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

def summarise_history(conversation_history,previous_question,fallback_pool,base_url,api_key):
    print("PLZ WAIT..\nSUMMARISING THE CONVERSATION SO FAR--\n")
    summary_fallback=list(fallback_pool)
    while summary_fallback:
        chosen_summary_model=random.choice(summary_fallback)
        try:
            summary_llm=ChatOpenAI(model=chosen_summary_model,base_url=base_url,api_key=api_key,timeout=200,max_retries=1)
            summary_data=summary_llm.invoke(
                [("system","Summarize the conversation so far. Split the summary into two clear sections: user questions and AI responses.")]+conversation_history
            ).content
            return [("assistant",f"Summary of previous context: {summary_data}"),("assistant",previous_question)],summary_data
        except Exception:
            summary_fallback.remove(chosen_summary_model)
    print("WARNING: All fallback models failed to summarize. Continuing with full context.")
    return conversation_history,None

def try_model_pool(model_pool,base_url,api_key,conversation_history,full_history,conversation_questions,previous_question,token_used:int,history_points:int,start:float,allowed_dataset_ids:set,catalog_context,selection_schema,is_fallback:bool=False):
    available_models=list(model_pool)
    while available_models:
        chosen_model=random.choice(available_models)
        if not is_fallback:
            print(f"Selected {chosen_model} for choosing datasets")
        try:
            selector_llm=ChatOpenAI(model=chosen_model,base_url=base_url,api_key=api_key,timeout=60,max_retries=1)
            
            response=selector_llm.with_structured_output(selection_schema,include_raw=True).invoke(
                [("system",f"""You are a dataset selector.
                Choose datasets strictly from the catalog below. Never invent or modify dataset IDs.
                End your response with one relevant follow-up question to refine dataset selection.

                CATALOG:
                {catalog_context}""")]+conversation_history
            )
            parsed=response["parsed"]

            if parsed is None:
                print(f"Model {chosen_model} threw an error. Retrying with another model.")
                available_models.remove(chosen_model)
                continue
            selected_ids=list(parsed.dataset_ids)

            if not selected_ids or any(ds_id not in allowed_dataset_ids for ds_id in selected_ids):
                print(f"Model {chosen_model} returned invalid or out-of-catalog dataset IDs. Retrying with another model.")
                available_models.remove(chosen_model)
                continue

            usage=response["raw"].usage_metadata
            tokens_from_router=usage.get("total_tokens",0) if usage else 0
            output_text="\n".join(f"- {ds_id}" for ds_id in selected_ids)

            if getattr(parsed,"reasoning",None):
                output_text=f"{parsed.reasoning}\n\nSelected datasets:\n{output_text}"

            token_used+=tokens_from_router
            history_points+=1

            conversation_history.append(("assistant",output_text))
            full_history.append(("assistant",output_text))

            print(f"\nSELECTED DATASETS\n{output_text}")

            followup_question=getattr(parsed,"question_asked","")

            if followup_question:
                previous_question=followup_question
                conversation_questions.append(previous_question)
                conversation_history.append(("assistant",previous_question))

            print(f"Response took {time.time()-start:.2f} seconds")
            print(f"Total tokens used are {token_used}.")
            return True,chosen_model,previous_question,token_used,history_points

        except Exception as e:
            print(f"Model {chosen_model} failed at the task ({e}).Retrying with another model." if is_fallback else f"Model {chosen_model} failed at the task({e}).Retrying with another model ")
            available_models.remove(chosen_model)

    return False,None,previous_question,token_used,history_points

def generate_assistant_response(model_pool,fallback_pool,base_url,api_key,conversation_history,full_history,conversation_questions,previous_question,token_used:int,history_points:int,start:float,allowed_dataset_ids:set,catalog_context,selection_schema):
    res=try_model_pool(model_pool,base_url,api_key,conversation_history,full_history,conversation_questions,previous_question,token_used,history_points,start,allowed_dataset_ids,catalog_context,selection_schema,is_fallback=False)
    if not res[0]:
        print("ALL MODELS FROM THE PRIMARY POOL FAILED. SWITCHING TO FALLBACK POOL OF MODELS.")
        res=try_model_pool(fallback_pool,base_url,api_key,conversation_history,full_history,conversation_questions,previous_question,token_used,history_points,start,allowed_dataset_ids,catalog_context,selection_schema,is_fallback=True)
    return res

if __name__=="__main__":
    pass