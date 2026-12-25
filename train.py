import math
import os
import torch
import torch.nn.functional as F
import time
from dataclasses import dataclass, asdict

from dataset_reader import get_batch
from model import SLM
from pathlib import Path

@dataclass 
class ModelConfig:
    vocab_size:int=9216
    d_model:int=256
    block_size:int=512
    n_heads:int=8
    n_layers:int=12


@dataclass
class TrainConfig:
    batch_size:int=32
    grad_accum_steps:int=2
    max_steps:int=5400
    max_learning_rate:int=5e-4
    min_learning_rate:int=max_learning_rate/10
    warmup_steps:int=250
    eval_interval:int=300
    eval_iters:int=40
    weight_decay:float=0.1

# batch_size - how many independent text sequences to process in parallel.
# block_size - how many tokens long each sequence is (context length).

def synchronize_gpu(device):
    if device=="cuda":
        torch.cuda.synchronize()


def configure_optimizer(model,weight_decay,learning_rate,device):
    trainable_parameters=[p for p in model.parameters() if p.requires_grad]
    decay_params=[p for p in trainable_parameters if p.dim()>=2]
    non_decay_params=[p for p in trainable_parameters if p.dim()<2]
    optim_groups=[{"params":decay_params,"weight_decay":weight_decay},{"params":non_decay_params,"weight_decay":0.0}]
    return torch.optim.AdamW(optim_groups,lr=learning_rate,betas=(0.9, 0.95),eps=1e-8,fused=(device=="cuda"))


def get_learning_rate(step,warmup_steps,max_steps,max_learning_rate,min_learning_rate):
    if step<warmup_steps:
        return max_learning_rate*(step+1)/warmup_steps
    if step>max_steps:
        return min_learning_rate
    decay_ratio=(step-warmup_steps)/(max_steps-warmup_steps)
    coefficient=(1.0+math.cos(math.pi*decay_ratio))/2
    return min_learning_rate+coefficient*(max_learning_rate-min_learning_rate)


def compute_bytes_per_token():
    papers=sorted((Path(__file__).resolve().parent/"dataset/arxiv_texts").glob("*.txt"))
    val_papers=papers[round(len(papers)*0.95):]
    val_bytes=sum(p.stat().st_size+16 for p in val_papers)
    val_tokens=(Path(__file__).resolve().parent/"tokenizer_core"/"val.bin").stat().st_size//2
    return val_bytes/val_tokens


@torch.no_grad()
def estimate_loss(model,eval_iters,batch_size,block_size,device):
    model.eval()
    out={}
    for split in ["train","val"]:
        losses=torch.zeros(eval_iters)
        for k in range(eval_iters):
            x,y=get_batch(split,batch_size=batch_size,block_size=block_size,device=device)
            with torch.amp.autocast(device_type=device,dtype=torch.bfloat16,enabled=(device=="cuda")):
                logits=model(x)
                loss=F.cross_entropy(logits.view(-1,logits.size(-1)),y.view(-1))
                losses[k]=loss.item()
        out[split]=losses.mean().item()
    model.train()
    return out


def train(model,optimizer,model_config,train_config,device,bytes_per_token):
    os.makedirs("models",exist_ok=True)
    archive_old_models("models")
    best_val_loss=float("inf")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    
    tokens_per_step=train_config.batch_size*model_config.block_size*train_config.grad_accum_steps

    synchronize_gpu(device)

    t0=time.perf_counter()

    for step in range(train_config.max_steps):
        learning_rate=get_learning_rate(step,
            train_config.warmup_steps,
            train_config.max_steps,
            train_config.max_learning_rate,
            train_config.min_learning_rate
            )
            
        for param_group in optimizer.param_groups:param_group["lr"]=learning_rate

        if step%train_config.eval_interval==0:

            if step==0:
                tok_per_sec=0
            
            if step>0:
                synchronize_gpu(device) 
                time_elapsed=time.perf_counter()-t0
                tok_per_sec=(train_config.eval_interval*tokens_per_step)/time_elapsed            

            losses=estimate_loss(model,
                train_config.eval_iters,
                train_config.batch_size,
                model_config.block_size,
                device
                    )

            val_bpb=losses["val"]/math.log(2)/bytes_per_token

            print(tok_per_sec,step,losses["train"],losses["val"],val_bpb,learning_rate)
            if losses["val"]<best_val_loss:
                best_val_loss=losses["val"]
                torch.save({"config":asdict(model_config),
                "model":model.state_dict(),
                "optimizer":optimizer.state_dict(),
                "step":step,
                "val_loss":best_val_loss},
                
                "models/best_model.pt"
                    )
        
            synchronize_gpu(device)
            t0=time.perf_counter()
                
        for micro_step in range(train_config.grad_accum_steps):
                x,y=get_batch("train",batch_size=train_config.batch_size,
                    block_size=model_config.block_size,
                    device=device
                        )
                with torch.amp.autocast(device_type=device,dtype=torch.bfloat16,enabled=(device=="cuda")):
                    logits=model(x)
                    loss=F.cross_entropy(logits.view(-1,logits.size(-1)),y.view(-1))/train_config.grad_accum_steps
                loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    synchronize_gpu(device)
    time_elapsed=time.perf_counter()-t0
    final_steps=train_config.max_steps%train_config.eval_interval or train_config.eval_interval
    tok_per_sec=(final_steps*tokens_per_step)/time_elapsed
    losses=estimate_loss(model,
            train_config.eval_iters,
            train_config.batch_size,
            model_config.block_size,
            device
                )

    val_bpb=losses["val"]/math.log(2)/bytes_per_token
    print(tok_per_sec,train_config.max_steps,losses["train"],losses["val"],val_bpb,learning_rate)
    
    if losses["val"]<best_val_loss:
        best_val_loss=losses["val"]
        torch.save({"config":asdict(model_config),
        "model":model.state_dict(),
        "optimizer":optimizer.state_dict(),
        "step":train_config.max_steps,
        "val_loss":best_val_loss},
        
        "models/best_model.pt"
            )        

def archive_old_models(model_dir="models"):
    models_directory=Path(model_dir)
    best_path=models_directory/"best_model.pt"

    if best_path.exists():
        i=1
        while (models_directory/f"best_model_old{i}.pt").exists():
            i+=1
        best_path.rename(models_directory/f"best_model_old{i}.pt")


if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    if not device=="cpu":
        torch.cuda.manual_seed_all(1337)

    model_config=ModelConfig()
    train_config=TrainConfig()

    model=SLM(**asdict(model_config)).to(device)
    optimizer=configure_optimizer(model,train_config.weight_decay,train_config.max_learning_rate,device)
    bytes_per_token=compute_bytes_per_token()
    train(model,optimizer,model_config,train_config,device,bytes_per_token)