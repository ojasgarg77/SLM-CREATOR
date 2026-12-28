import os
# from datasets import load_dataset
# from langchain_openai import ChatOpenAI
# from dotenv import env
from pathlib import Path
import sys

NVIDIA_ROUTING_MODELS={
    "Dedicated_Routers":["nvidia/nemotron-3.5-decision-8b","perplexity-ai/pplx-decider-v1.3"],
    "Fast_Structured_Chat":["nvidia/nemotron-3.5-bolt-e4b","nvidia/nemotron-3.5-lightning-30b-a3b","nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"],
    "Deep_Reasoning":["nvidia/nemotron-3-ultra-550b-a55b","moonshotai/kimi-k3.1-pro","stepfun-ai/step-5-preview"],
    "General_Multimodal":["nvidia/nemotron-3.5-super-vl-120b-a12b","z-ai/glm-5.3-flash","minimaxai/minimax-m3.1-flash","poolside/laguna-xs-2.1","thinkingmachines/inkling-2-mini","thinkingmachines/inkling-2-small"]
    }

DATASET_CHOICES={
    "1":"AR5IV",
    "2":"OWN_CHOICE",
    "3":"PICK_OWN",
    "4":"API_USE",
    "5":"OWN_MODEL"
}

def dataset_choice():
    while True:
        choice=input("""WHICH DATASET DO YOU WANT TO TRAIN UR MODEL ON--
            1.  AR5IV NEURAL NETWORKS TEXT (CLEANED NATIVELY [BEST RESULTS] ,MOST RECOMMENDED)
            2.  ANY TXT FILES, OF YOUR CHOICE
            3.  PICK ON YOUR OWN FROM THE CHOICES WE OFFER
            4.  UNSURE?, CHAT WITH AN AI TO FIGURE IT OUT (API KEY REQUIRED)
            5.  WANT TO CHAT WITH A MODEL TRAINED ON CONSUMER HARDWARE USING THIS SAME PROJECT?
            """).strip().upper()

        if choice in DATASET_CHOICES:
            choice=DATASET_CHOICES[choice]
            break
        elif choice in DATASET_CHOICES.values():
            break
        else:
            print("Not a valid option,try again")
    
    return choice

def ar5iv_path():
    root_dir=Path(__file__).resolve().parents[1]
    if str(root_dir) not in sys.path:
        sys.path.insert(0,str(root_dir))
    from download_arxiv_text import main
    main()

def pick_own_choice_dataset():
    path_to_datasets=Path(__file__).resolve().parent/"datasets.json"

    if not path_to_datasets.exists():
        print("DATASETS.JSON DOESNT EXIST.")
        sys.exit(1)

    from choose_own import main
    main()

if __name__=="__main__":
    choice=dataset_choice()
    if choice=="AR5IV":
        print("\nSTART DOWNLOADING AR5IV PAPERS.\n")
        ar5iv_path()
    if choice=="PICK_OWN":
        pick_own_choice_dataset()
    else:
        pass