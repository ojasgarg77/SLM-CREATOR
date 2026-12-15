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