import os
import shutil
import subprocess
import json
import sys
import csv
import io
import time
import statistics
import inspect
from pathlib import Path 

def has_bf16_support(gpu_index:int)->bool:
    if not torch.cuda.is_available():
        return False
    
    sig=inspect.signature(torch.cuda.is_bf16_supported)

    if "including_emulation" in sig.parameters:
        with torch.cuda.device(gpu_index):
            return torch.cuda.is_bf16_supported(including_emulation=False)
    props=torch.cuda.get_device_properties(gpu_index)
    return getattr(props,"major",0)>=8


def resolve_pytorch_index(expected_name:str, fallback_idx:int)->int:
    count=torch.cuda.device_count()
    if count==0:
        return fallback_idx
    for i in range(count):
        torch_name=torch.cuda.get_device_name(i)
        if expected_name and (expected_name.lower() in torch_name.lower() or torch_name.lower() in expected_name.lower()):
            return i
    if 0<=fallback_idx<count:
        return fallback_idx
    else:
        return 0


def compute_TFLOPS(architecture_type,gpu_index=0,expected_name="",warmup_seconds=12.0,num_runs=10)->int:
    if architecture_type=="cpu":
        print("\nSkipped TFLOPS calculation due to absence of GPU.")
        return 0.0
    n=4096
    tflops_computed_list=[]
    operations_per_run=20

    if architecture_type in ("cuda","modern-rocm","legacy-rocm"):
        verified_index=resolve_pytorch_index(expected_name,gpu_index)
        device=f"cuda:{verified_index}"
    else:
        device="cpu"
        return 0.0
    
    if has_bf16_support(verified_index):
        precision=torch.bfloat16
        print("\nPRECISION-- bfloat16.(Native hardware support checked.)")
    else:
        precision=torch.float32
        print("\nPRECISION-- float32. Native bfloat16 is not supported.(SLOW EMULATION IS AVOIDED COMPLETELY.)")

    matrix=torch.randn(n,n,device=device,dtype=precision)

    print("EXECUTING WARM UP TEST ON GPU TO SETTLE PAST BOOST CLOCKS--")
    
    warmup_start=time.perf_counter()

    while (time.perf_counter()-warmup_start)<warmup_seconds:
        _=matrix @ matrix
    torch.cuda.synchronize(device)

    for i in range(1,num_runs+1):
        torch.cuda.synchronize(device)   
        start=time.perf_counter()

        for _ in range(operations_per_run):
            matrix_multiplied=matrix @ matrix

        torch.cuda.synchronize(device)   
        end=time.perf_counter()
        del matrix_multiplied

        elapsed_time=end-start
        work=2*(n**3)*operations_per_run
        tflops=work/(elapsed_time*(10**12))
        print(f"Achieved TFLOPS for run {i}--{tflops:.2f}\n")
        tflops_computed_list.append(tflops)

    median_tflops=statistics.median(tflops_computed_list)
    print(f"Median TFLOPS computed is--{median_tflops}")
    return median_tflops


def ask_training_time()->int:
    while True:
        training_time=input("Please input the time u have for training the model (in hours)--").strip()
        try:
            input_time=int(training_time)
            while True:
                if input_time<=0:
                    print("Training time must be greater than 0\n")
                    training_time=input("Please input the time u have for training the model (in hours)--").strip()
                    input_time=int(training_time)
                else:
                    break
            print(f"Your chosen time for training is: {input_time} hours.")
            while True:
                surity_check=input(f"Are you sure u want to allocate {input_time} hours for model training? (y/n) ").lower().strip()
                if surity_check in ("y","yes"):
                    return input_time
                elif surity_check in ("n","no"):
                    break
                else:
                    print("Invalid input.Please enter 'y' or 'n'\n")
        except ValueError:
            print("Please input a valid time limit.")


def scan_hardware():
    targeted_gpus=[]
    run_settings={
        "check":True,
        "stdout":subprocess.PIPE,
        "stderr":subprocess.DEVNULL,
        "text":True,
        "encoding":"utf-8",
        "timeout":10
    }
    if sys.platform=="win32":
        run_settings["creationflags"]=subprocess.CREATE_NO_WINDOW

    nvidia_bin=shutil.which("nvidia-smi")
    if not nvidia_bin:
        fallback_path=("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe")
        if os.path.exists(fallback_path):   
            nvidia_bin=fallback_path
    if nvidia_bin:
        try:
            command_nvidia=[ nvidia_bin, "--query-gpu=gpu_name,memory.total", "--format=csv,noheader,nounits"]
            output_cmd_nvidia=subprocess.run(command_nvidia, **run_settings)
            output_nvidia=output_cmd_nvidia.stdout.strip().splitlines()
            for idx,line in enumerate(output_nvidia):
                gpu_conditions=line.strip().split(',')
                gpu=gpu_conditions[0]
                vram=int(gpu_conditions[1])
                print(f"GPU is {gpu}.The VRAM is {vram}")
                targeted_gpus.append(("cuda",vram,idx,gpu.strip()))
        except (subprocess.SubprocessError,OSError):
            pass
    if shutil.which("amd-smi"):
        try:
            command_amd=["amd-smi", "static", "--json"]
            output_cmd_amd=subprocess.run(command_amd, **run_settings)
            output_amd=json.loads(output_cmd_amd.stdout)
            devices=output_amd.get("devices",[])
            for idx,device in enumerate(devices):
                gpu_amd=device["asic"]["market_name"]
                vram_amd=str(device["vram"]["total"])

                if not vram_amd.isdigit():
                    continue
                vram_amd=int(vram_amd)

                if int(vram_amd)>1_000_000:
                    vram_mib=vram_amd//(1024*1024)
                else:
                    vram_mib=vram_amd
                if vram_mib<1024:
                    continue
                print(f"GPU is {gpu_amd}.The VRAM is {vram_mib}")
                targeted_gpus.append(("modern-rocm", vram_mib, idx, gpu_amd.strip()))
        except(subprocess.SubprocessError,KeyError,json.JSONDecodeError,OSError):
            pass   
    elif shutil.which("rocm-smi") or shutil.which("rocminfo"):
        try:
            command_amd_legacy=["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--csv"]
            output_cmd_amd_legacy=subprocess.run(command_amd_legacy, **run_settings)
            csv_data=output_cmd_amd_legacy.stdout.strip()
            reader=csv.DictReader(io.StringIO(csv_data))
            for idx,row in enumerate(reader):
                gpu_amd_legacy=row.get("Device Name") or row.get("card0") or "Unknown AMD GPU"
                vram_raw=row.get("VRAM Total Memory (B)")
                if vram_raw and vram_raw.isdigit():
                    vram_amd_legacy=int(vram_raw)
                    if vram_amd_legacy>1_000_000:
                        vram_legacy_mib=vram_amd_legacy//(1024*1024)
                    else:
                        vram_legacy_mib=vram_amd_legacy
                    if vram_legacy_mib<1024:
                        continue
                    print(f"GPU is {gpu_amd_legacy}.The VRAM is {vram_legacy_mib}")
                    targeted_gpus.append(("legacy-rocm", vram_legacy_mib, idx, gpu_amd_legacy.strip()))
            print("ROCm ARCHITECTURE DETECTED.")
        except (subprocess.SubprocessError,OSError,json.JSONDecodeError):
            pass    

    if len(targeted_gpus)==0:
        return ("cpu", 0, 0, "CPU")
    if len(targeted_gpus)==1:
        return targeted_gpus[0] 
    if len(targeted_gpus)>=2:
        
        for index,(architecture,vram,native_idx,name) in enumerate(targeted_gpus):
            print(f"[{index}]--{name} --  Architecture:{architecture}, VRAM:{vram}MB")
        while True:
            try:
                gpu_choice=int(input("SELECT A GPU INDEX NUMBER FOR TRAINING:\n"))
                if 0 <= gpu_choice < len(targeted_gpus):
                    return targeted_gpus[gpu_choice]
                print("INVALID INDEX NUMBER. PLEASE SELECT A VALID INDEX.(1/2/3.........)")
            except ValueError:
                print("PLEASE ENTER A VALID NUMBER.")


def identify_os()->str:
    base_path=os.path.join("sizer_core", "target", "release", "sizer_core")
    if sys.platform=="win32":
        return base_path+".exe"
    return base_path


def dataset_tokens()->int:
    path_to_train=Path(__file__).resolve().parent/"tokenizer_core"/"train.bin"
    byte_size=path_to_train.stat().st_size
    token_count=byte_size//2
    if token_count==0:
        print(f"{path_to_train} is empty (0 tokens).\nEither add your desired txt file data or download a couple of papers from download_arxiv_text.py and run the tokenizer.")
        sys.exit(1)
    return token_count
    

if __name__=="__main__":
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    print("HARDWARE ARCHITECTURE CHECKER AND ANALYZER\n")

    detected_hardware=scan_hardware()

    if detected_hardware[0]=="cpu":
        print("NO DEDICATED AI-GPU DRIVERS DETECTED.")
    else:
        try:
            import torch
        except ImportError:
            print("GPU DETECTED,BUT PYTORCH IS NOT INSTALLED.PLEASE INSTALL PYTORCH WITH CUDA/ROCm SUPPORT.")
            sys.exit(1)

        allocated_time=ask_training_time()
        tflops_computed=compute_TFLOPS(detected_hardware[0],
            gpu_index=int(detected_hardware[2]),
            expected_name=detected_hardware[3]
            )

        total_dataset_tokens=dataset_tokens()
        sizer_binary=identify_os()
        if sys.platform !="win32" and os.path.exists(sizer_binary):
            os.chmod (sizer_binary, 0o755)
        while True:
            try:
                result=subprocess.run([sizer_binary]
                ,input=f"{detected_hardware[1]}\n{allocated_time}\n{tflops_computed}\n{total_dataset_tokens}\n",text=True,check=True,capture_output=True)
                total_params=int(result.stdout.strip())
                print(f"MAXIMUM THEORETICAL PARAMETERS FOR THE MODEL IS--{total_params}")
                if total_params==100_000_000:
                    print(f"\nMAXIMUM LIMIT FOR THE PROGRAM REACHED-{total_params}")
                break
            except FileNotFoundError:
                print("\nENSURE THAT U HAVE FOLLOWED ALL INSTRUCTIONS, HAVE RUST INSTALLED AND (sizer_core) SET UP AND DATASET SET UP.")
                choice=input("AFTER COMPLETING PRESS ENTER: (OR TYPE q to quit)").strip().lower()
                if choice=="q":
                    break
            except subprocess.CalledProcessError as eprintln_error:
                print("EXIT CODE", eprintln_error.returncode)
                print("RUST SIDE ERROR", eprintln_error.stderr)
                break
# sizer_core stdin contract: line 1 = VRAM (MiB), line 2 = hours, line 3 = tflops_computed line 4 = total dataset tokens.