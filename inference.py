from model import SLM
import torch
import torch.nn.functional as F
import struct
from pathlib import Path
import regex

SPECIAL_TOKENS=(
    "[cite]",
    "<|endoftext|>",
    "[title]",
    "[abstract]",
    "[body]",
    "[section]",
    "[eq]",
    "[proof]"
    )

SPECIAL_REGEX=regex.compile(r"<\|endoftext\|>|\[cite\]|\[title\]|\[abstract\]|\[body\]|\[section\]|\[eq\]|\[proof\]")

CLEAN_TEXT_WAY=regex.compile(r"<\|endoftext\|>|\[cite\]|\[title\]|\[abstract\]|\[body\]|\[section\]|\[eq\]|\[proof\]|\$| ?\p{L}+| ?\p{N}+|[^\s\p{L}\p{N}$]+|\s+")

class BPETokenizer():
    def __init__(self,merges_path):
        self.vocab={i:bytes([i]) for i in range(256)}
        self.special_to_id={}

        for idx,tok in enumerate(SPECIAL_TOKENS):
            self.special_to_id[tok]=256+idx
            self.vocab[256 + idx] = tok.encode("utf-8")
        
        data=Path(merges_path).read_bytes()

        if len(data)%6 !=0:
            print(f"CORRUPTED BINARY FILE. FLIE SIZE({len(data)} BYTES) ISNT A MULTIPLE OF 6")
        self.merges={}
        for left,right,merged_id in struct.iter_unpack("<HHH",data):
            self.merges[(left,right)]=merged_id
            self.vocab[merged_id]=self.vocab[left]+self.vocab[right]

    def _split_text(self,text):
        chunks=[]
        last_idx=0
        for mat in SPECIAL_REGEX.finditer(text):
            seg=text[last_idx:mat.start()]
            if seg:
                chunks.extend(CLEAN_TEXT_WAY.findall(seg))
            chunks.append(mat.group(0))
            last_idx=mat.end()
        rem=text[last_idx:]
        if rem:
            chunks.extend(CLEAN_TEXT_WAY.findall(rem))
        return chunks

    def encode(self,text):
        out_ids=[]
        for chunk in self._split_text(text):
            if chunk in self.special_to_id:
                out_ids.append(self.special_to_id[chunk])
                continue
            tokens=list(chunk.encode("utf-8"))
            while len(tokens)>=2:
                best_pair=None
                best_id=float("inf")
                for i in range(len(tokens)-1):
                    pair=(tokens[i],tokens[i+1])
                    if pair in self.merges and self.merges[pair]<best_id:
                        best_id=self.merges[pair]
                        best_pair=pair
                if best_pair is None:
                    break
                merged=[]
                i=0
                while i<len(tokens):
                    if i+1<len(tokens) and (tokens[i],tokens[i + 1])==best_pair: 
                        merged.append(best_id)
                        i+=2
                    else:
                        merged.append(tokens[i])
                        i+=1
                tokens=merged
            out_ids.extend(tokens)
        return out_ids
    
    def decode(self,ids):
        raw=b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8",errors="replace")

def load_model(checkpoint_path,device):
    checkpoint=torch.load(checkpoint_path,map_location=device,weights_only=True)
    model=(SLM(**checkpoint["config"]).to(device))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model,checkpoint["config"]

def sample_next_token(logits,seen_ids,temperature=0.8,top_k=50,top_p=0.9,repetition_penalty=1.2):
    logits=logits[:,-1,:]
    if temperature<=0.0:
        return torch.argmax(logits,dim=-1,keepdim=True)

    if repetition_penalty!=1:
        generated_ids=seen_ids
        if generated_ids is not None and len(generated_ids)>0:
            unique_ids=torch.as_tensor(generated_ids,dtype=torch.long,device=logits.device).unique()
            # .unique() strips out duplicated token ids and returns a 1D tensor of distinct tokens.
            score=logits[:,unique_ids]

            score=torch.where(score<0,score*repetition_penalty,score/repetition_penalty)

            logits[:,unique_ids]=score

    logits=logits/temperature
    if top_k>0:
        top_vals,_=torch.topk(logits,min(top_k,logits.size(-1)))
        logits=logits.masked_fill(logits<top_vals[:,-1:],float("-inf"))

    if 0.0<top_p<1.0:
        sorted_logits,sorted_indices=torch.sort(logits,descending=True)
        cum_probs=torch.cumsum(F.softmax(sorted_logits,dim=-1),dim=-1)
        sorted_mask=cum_probs>top_p
        # Flags every token where the running total probability (cum_probs) exceeds the threshold (top_p).

        sorted_mask[...,1:]=sorted_mask[...,:-1].clone()
        # Shifts the entire boolean mask one position to the right along the vocabulary dimension, .clone() is madatory as pytorch throws a runtime error if you overwrite a slice of a tensor using an overlapping slice of the same tensor in-place

        sorted_mask[...,0]=False
        # Forces the very first element (the highest-probability token) to False -- (keep).

        mask=sorted_mask.scatter(1,sorted_indices,sorted_mask)
        logits=logits.masked_fill(mask,float("-inf"))

    probs=F.softmax(logits,dim=-1)
    return torch.multinomial(probs,num_samples=1)

@torch.inference_mode()
def generate(model,tokenizer,prompt,device,config,max_new_tokens=768,temperature=0.8,top_k=50,top_p=0.9,repetition_penalty=1.2):
    prompt_ids=tokenizer.encode(prompt)

    prompt_ids=prompt_ids[-config["block_size"]:]
    seen_ids=list(prompt_ids)
    start_pos=len(prompt_ids)
    eos_id=tokenizer.special_to_id["<|endoftext|>"]

    max_new_tokens=min(max_new_tokens,config["block_size"]-len(prompt_ids))
    idx=torch.tensor([prompt_ids],dtype=torch.long,device=device) 
    logits,kv_caches=model(idx,kv_caches=[],start_pos=0)

    for _ in range(max_new_tokens):

        if start_pos>=config["block_size"]:
            break

        next_token=sample_next_token(logits,seen_ids,temperature=temperature,top_k=top_k,top_p=top_p,repetition_penalty=repetition_penalty)

        token_id=next_token.item()
        if token_id==eos_id:
            break

        seen_ids.append(token_id)
        yield tokenizer.decode([token_id])
        logits,kv_caches=model(next_token,kv_caches=kv_caches,start_pos=start_pos)
        start_pos += 1

if __name__=="__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer=BPETokenizer("tokenizer_core/merges.bin")
    model,config=load_model("models/best_model.pt", device)
    for chunk in generate(model,tokenizer,"[title] ",device,config):
        print(chunk,end="",flush=True)
        