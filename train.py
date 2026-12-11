import math
import os
import torch
import torch.nn.functional as F

from dataset_reader import get_batch
from model import SLM
from pathlib import Path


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


def train(model,optimizer,max_steps,grad_accum_steps,warmup_steps,max_learning_rate,min_learning_rate,eval_interval,eval_iters,batch_size,block_size,device,bytes_per_token):
    os.makedirs("checkpoints",exist_ok=True)
    best_val_loss=float("inf")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for step in range(max_steps):
        learning_rate=get_learning_rate(step,warmup_steps,max_steps,max_learning_rate,min_learning_rate)
        for param_group in optimizer.param_groups:param_group["lr"]=learning_rate

        if step%eval_interval==0:
            losses=estimate_loss(model,eval_iters,batch_size,block_size,device)
            val_bpb=losses["val"]/math.log(2)/bytes_per_token

            print(step,losses["train"],losses["val"],val_bpb,learning_rate)
            if losses["val"]<best_val_loss:
                best_val_loss=losses["val"]
                torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"step":step,"val_loss":best_val_loss},"checkpoints/best_model.pt")
                
        for micro_step in range(grad_accum_steps):
                x,y=get_batch("train",batch_size=batch_size,block_size=block_size,device=device)
                with torch.amp.autocast(device_type=device,dtype=torch.bfloat16,enabled=(device=="cuda")):
                    logits=model(x)
                    loss=F.cross_entropy(logits.view(-1,logits.size(-1)),y.view(-1))/grad_accum_steps
                loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
                    

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    if not device=="cpu":
        torch.cuda.manual_seed_all(1337)

    block_size=512
    n_heads=8
    d_model=256
    n_layers=6
    batch_size=16
    vocab_size=9216
    grad_accum_steps=4
    max_steps=2400
    max_learning_rate=6e-4
    min_learning_rate=max_learning_rate/10
    warmup_steps=100
    eval_interval=200
    eval_iters=20
    weight_decay=0.1


    model=SLM(vocab_size=vocab_size,d_model=d_model,block_size=block_size,n_heads=n_heads,n_layers=n_layers).to(device)
    optimizer=configure_optimizer(model,weight_decay,max_learning_rate,device)
    bytes_per_token=compute_bytes_per_token()
    train(model,optimizer,max_steps,grad_accum_steps,warmup_steps,max_learning_rate,min_learning_rate,eval_interval,eval_iters,batch_size,block_size,device,bytes_per_token)