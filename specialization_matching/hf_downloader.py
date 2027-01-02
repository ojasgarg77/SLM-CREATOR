import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path,PurePosixPath

DEFAULT_OUT=Path(__file__).resolve().parent/"hf_downloads"

from constants import (
    ALLOWED_EXTENSIONS,
    BOILERPLATE_BASENAMES,
    BOILERPLATE_DIR_PARTS,
)

@dataclass
class RepoFileEntry:
    path:str
    size:int

def is_boilerplate(path):
    p=PurePosixPath(path.lstrip("/"))
    parts_lower={part.lower() for part in p.parts[:-1]}

    if parts_lower&BOILERPLATE_DIR_PARTS:
        return True

    name_lower=p.name.lower()
    if name_lower in BOILERPLATE_BASENAMES:
        return True

    if name_lower.startswith(("readme.","license.","contributing.","code_of_conduct.","security.")):
        return True

    return False

def is_allowed_file(path):
    if is_boilerplate(path):
        return False
    return PurePosixPath(path).suffix.lower() in ALLOWED_EXTENSIONS


def parse_amount(raw):
    s=raw.strip().lower().replace("_","").replace(",","")

    if s in ("all","full","repo","snapshot"):
        return ("all",None)

    m=re.fullmatch(r"(\d+(?:\.\d+)?)\s*(b|kb|mb|gb|tb|k|m)?",s)

    if not m:
        raise ValueError("Use rows (e.g. 5000, 50k), size (e.g. 250MB, 2GB), or 'all'.")

    val=float(m.group(1))

    unit=m.group(2) or ""
    if val<=0:
        raise ValueError("Amount must be greater than 0.")

    byte_mult={"b":1,"kb":1024,"mb":1024**2,"gb":1024**3,"tb":1024**4}
    row_mult={"":1,"k":1_000,"m":1_000_000}

    if unit in byte_mult:
        return ("bytes",int(val*byte_mult[unit]))
    if unit in row_mult:
        return ("rows",int(val*row_mult[unit]))

    raise ValueError(f"Unsupported unit '{unit}'.")

def list_filtered_repo_files(repo_id,token=None):
    from huggingface_hub import HfApi
    api=HfApi(token=token or os.getenv("HF_TOKEN"))
    entries=[]
    stripped=0
    try:
        tree=api.list_repo_tree(repo_id=repo_id,repo_type="dataset",recursive=True,expand=True)
        for node in tree:
            if getattr(node,"type",None)!="file":
                continue

            path=getattr(node,"path","") or getattr(node,"rfilename","")
            size=int(getattr(node,"size",0) or 0)

            if not path:
                continue

            if is_allowed_file(path):
                entries.append(RepoFileEntry(path=path,size=size))
            else:
                stripped+=1
        return entries,stripped

    except Exception:
        info=api.dataset_info(repo_id=repo_id,files_metadata=True)

        for sib in info.siblings or []:
            path=sib.rfilename
            size=int(getattr(sib,"size",0) or 0)

            if is_allowed_file(path):
                entries.append(RepoFileEntry(path=path,size=size))
                
            else:
                stripped+=1
        return entries,stripped

def select_files_for_byte_budget(entries,max_bytes):
    if max_bytes is None:
        return entries
    selected=[]
    total=0

    for entry in sorted(entries,key=lambda e:(e.size==0,e.size,e.path)):
        if entry.size>0 and total+entry.size>max_bytes and selected:
            break
        
        selected.append(entry)
        total+=entry.size
    return selected

def download_files_from_hf(repo_id,out_dir,amount_raw="all",split="train",config_name=None,token=None):
    from huggingface_hub import hf_hub_download
    mode,target=parse_amount(amount_raw)
    hf_token=token or os.getenv("HF_TOKEN")

    out_dir.mkdir(parents=True,exist_ok=True)

    if mode=="rows":

        from datasets import get_dataset_config_names,load_dataset

        if not config_name:
            try:
                cfgs=get_dataset_config_names(repo_id)
                if cfgs:
                    config_name=cfgs[0]

            except Exception:
                pass

        load_kwargs={"split":split,"streaming":True,"token":hf_token}

        if config_name:
            load_kwargs["name"]=config_name

        ds=load_dataset(repo_id,**load_kwargs)

        out_file=out_dir/f"{re.sub(r'[^A-Za-z0-9._-]+','_',split)}.jsonl"
        rows_written=0
        bytes_written=0
        with out_file.open("w",encoding="utf-8") as fh:

            for row in ds:
                if target is not None and rows_written>=target:
                    break

                line=json.dumps(row,ensure_ascii=False,default=str)+"\n"
                fh.write(line)
                rows_written+=1
                bytes_written+=len(line.encode("utf-8"))

        manifest={
            "repo_id":repo_id,"mode":mode,"target_rows":target,
            "rows_written":rows_written,"bytes_written":bytes_written,
            "output_file":str(out_file)
        }

        (out_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")

        return manifest

    allowed_entries,stripped_count=list_filtered_repo_files(repo_id,token=hf_token)
    chosen_entries=select_files_for_byte_budget(allowed_entries,max_bytes=target if mode=="bytes" else None)
    downloaded=[]
    total_bytes=0


    for entry in chosen_entries:
        local_path=hf_hub_download(
            repo_id=repo_id,repo_type="dataset",
            filename=entry.path,local_dir=str(out_dir),token=hf_token,
        )

        actual_size=Path(local_path).stat().st_size if Path(local_path).exists() else entry.size
        total_bytes+=actual_size
        downloaded.append({"path":entry.path,"bytes":actual_size,"local_path":local_path})

    manifest={
        "repo_id":repo_id,"mode":mode,"target_bytes":target,

        "stripped_boilerplate_or_blocked_count":stripped_count,

        "allowed_files_found":len(allowed_entries),

        "files_downloaded":len(downloaded),"bytes_downloaded":total_bytes,

        "files":downloaded
    }

    (out_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest

def main():
    p=argparse.ArgumentParser(description="Download filtered files from a Hugging Face dataset repo.")
    p.add_argument("repo_id",help="HF dataset ID")
    p.add_argument("-o","--out",type=Path,default=None,help="Output directory")
    p.add_argument("-a","--amount",default="all",help="e.g. 5000, 250MB, 2GB, or all")
    p.add_argument("--split",default="train",help="Split name for row-mode streaming")
    p.add_argument("--config",default=None,help="Subset/config name for row-mode streaming")
    p.add_argument("--token",default=None,help="Optional HF token")

    args=p.parse_args()

    out_dir=args.out or (DEFAULT_OUT/args.repo_id.replace("/","__"))
    
    result=download_files_from_hf(
        repo_id=args.repo_id,out_dir=out_dir,amount_raw=args.amount,
        split=args.split,config_name=args.config,token=args.token,
    )
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()