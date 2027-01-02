import os
from pathlib import Path
import sys
import special_tokens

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

def api_use_path():
    input("THIS STEP REQUIRES EXTRA DEPENDENCIES AND AN EXTERNAL OPENROUTER/NVIDIA API KEY. \nPRESS ENTER TO CONTINUE.")
    import importlib.util
    API_USE_DIR=Path(__file__).resolve().parent/"api_use"
    env_exists=(API_USE_DIR/".env").is_file()
    deps_installed=importlib.util.find_spec("langchain_openai") is not None and importlib.util.find_spec("dotenv") is not None

    if not env_exists or not deps_installed:
        print("[INFO] First-time API_USE setup required. Running setup...")
        from api_use.setup import main as run_api_setup
        run_api_setup()

    from api_use.orchestrator import main 
    main()

if __name__=="__main__":
    choice=dataset_choice()
    if choice=="AR5IV":
        print("\nSTART DOWNLOADING AR5IV PAPERS.\n")
        ar5iv_path()
    elif choice=="PICK_OWN":
        pick_own_choice_dataset()
    elif choice=="API_USE":
        api_use_path()
    else:
        pass