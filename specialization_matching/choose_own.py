import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_JSON=Path(__file__).resolve().parent/"datasets.json"

def clear():
    os.system("cls" if os.name=="nt" else "clear")

def open_url(url):
    cmds={"darwin":["open",url],"nt":["cmd","/c","start","",url]}
    cmd=cmds.get(sys.platform if sys.platform=="darwin" else os.name,["xdg-open",url])
    
    try:
        subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        return True
    except:
        return False

def copy_text(text):
    if sys.platform=="darwin":
        tools=[["pbcopy"]]

    elif os.name=="nt":
        tools=[["clip"]]

    else:
        tools=[[t,"-selection","clipboard"] if t!="wl-copy" else [t]
               for t in ("wl-copy","xclip","xsel") if shutil.which(t)][:1]

    for cmd in tools:
        try:
            if subprocess.run(cmd,input=text.encode(),check=False,timeout=3).returncode==0:
                return True
        except:
            continue
    return False

def fmt_dl(n):
    n=int(n or 0)
    return f"{n/1e6:.1f}M" if n>=1e6 else f"{n/1e3:.1f}k" if n>=1e3 else str(n)

def item_matches(cat,d,term):
    return not term or any(term in str(v).lower() for v in (cat,d.get("id",""),d.get("license","")))

def dataset_view(cat,d):
    ds_id,lic,dl=d.get("id","unknown"),d.get("license","not listed"),int(d.get("downloads",0) or 0)
    url=f"https://huggingface.co/datasets/{ds_id}"
    cli=f"huggingface-cli download {ds_id} --repo-type dataset"
    status=""
    
    while True:
        clear()
        print(f"ROOT ──▶ {cat} ──▶ {ds_id}\n"+"="*72)
        for k,v in [("ID",ds_id),("License",lic),("Downloads",f"{dl:,}"),("URL",url),("CLI",cli)]:
            print(f"  {k:<10}: {v}")

        print("="*72)
        if status:
            print(f"Status: {status}")
            status=""

        cmd=input("[s] select  [o] open  [c] id  [u] url  [d] cli  [b] back > ").strip().lower()
        if cmd=="s":
            return ds_id
        if cmd in ("b",""):
            return None
        if cmd=="q":
            sys.exit(0)

        actions={"o":("Opened",lambda:open_url(url)),"c":("ID",lambda:copy_text(ds_id)),
                 "u":("URL",lambda:copy_text(url)),"d":("CLI",lambda:copy_text(cli))}

        if cmd in actions:
            label,fn=actions[cmd]
            ok=fn()
            status=f"{label} {'opened' if cmd=='o' and ok else 'copied' if ok else 'failed'}."
        else:
            status=f"Unknown: '{cmd}'"


def help_view():
    clear()
    print(f"""HELP & CONTROLS
{"="*64}
HOW TO USE:
  • Type a command or number and press ENTER.
  • Navigate: Main Menu ──▶ Category ──▶ Dataset Details.

FILTERS (Main Menu):
  • /<term>   : Search by category name, dataset ID, or license
                (Examples: /mit, /apache, /vision, /squad)
  • c / clear : Reset active filter and show all categories

NAVIGATION & ACTIONS:
  • <#>       : Open category or inspect dataset by number
  • s         : Select dataset and return ID to downloader
  • o         : Open dataset page in web browser
  • c         : Copy dataset ID (in Dataset view)
  • u         : Copy dataset URL
  • d         : Copy huggingface-cli download command
  • b / Enter : Go back one screen
  • q         : Quit script
{"="*64}""")
    input("Press Enter to return > ")


def category_view(cat,items):
    while True:
        clear()
        print(f"ROOT ──▶ {cat} ({len(items)})\n"+"="*72)

        for i,d in enumerate(items,1):
            branch="└──" if i==len(items) else "├──"
            pad="      " if i==len(items) else "  │   "
            print(f"  {branch} [{i:2d}] {d.get('id','unknown')}\n{pad}license: {d.get('license','not listed')} | downloads: {fmt_dl(d.get('downloads'))}")

        print("="*72)
        raw=input("<#> inspect | b back | q quit > ").strip().lower()

        if raw in ("b",""):
            return None
        if raw in ("q","quit","exit"):
            sys.exit(0)

        if raw.isdigit() and 1<=int(raw)<=len(items):
            picked=dataset_view(cat,items[int(raw)-1])
            if picked:
                return picked

def main(json_file=DEFAULT_JSON):
    data=json.loads(Path(json_file).read_text(encoding="utf-8"))
    term,status="",""

    while True:
        clear()
        cats=sorted(data)
        visible=[]
        print("HF DATASETS\n"+"="*64+(f"\nFilter: '{term}'\n" if term else ""))

        for cat in cats:
            items=data.get(cat) or []
            matched=[d for d in items if item_matches(cat,d,term)]

            if term and not matched:
                continue
            visible.append((cat,matched if term else items))
            label=f"{len(matched)}/{len(items)}" if term else str(len(items))
            print(f"├── [{len(visible):2d}] {cat:<24} ({label})")

        print(f"└── [ h] Need Help? (Controls & Filters)")


        print("="*64)
        if status:
            print(f"Status: {status}")
            status=""

        raw=input("<#> open | /<term> filter | c clear | h help | q quit > ").strip()
        if not raw:
            continue
        low=raw.lower()

        if low in ("q","quit","exit"):
            return None
        if low in ("h","help","?"):
            help_view()
        elif low in ("c","clear"):
            term=""

        elif raw.startswith("/"):
            term=raw[1:].strip().lower()

        elif raw.isdigit() and 1<=int(raw)<=len(visible):
            cat,items=visible[int(raw)-1]
            picked=category_view(cat,items)
            if picked:
                return picked
        else:
            status=f"Unknown: '{raw}'"

def download_picked(repo_id):
    from hf_downloader import DEFAULT_OUT,download_files_from_hf,parse_amount

    print(f"\nSelected: {repo_id}")
    amount=input("How much data? (e.g. 5000, 250MB, 2GB, all) [all] > ").strip() or "all"

    config_name=None
    mode,_=parse_amount(amount)

    if mode=="rows":
        try:
            from datasets import get_dataset_config_names
            cfgs=get_dataset_config_names(repo_id)
            if cfgs:
                config_name=input(f"Config ({', '.join(cfgs)}) [{cfgs[0]}] > ").strip() or cfgs[0]
        except Exception:
            pass

    out_dir=DEFAULT_OUT/repo_id.replace("/","__")
    manifest=download_files_from_hf(repo_id=repo_id,out_dir=out_dir,amount_raw=amount,config_name=config_name)
    print(json.dumps(manifest,indent=2))
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("-f","--file",type=Path,default=DEFAULT_JSON)
    args=p.parse_args()
    picked=main(args.file)
    if picked:
        download_picked(picked)