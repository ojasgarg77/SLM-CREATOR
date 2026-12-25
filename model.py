import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import math

def precompute_rope(block_size,head_dim,base):
    # This function is the lookup table for cos and sin for every position from 0 to block_size-1.

    idx=torch.arange(0,head_dim,2).float()
    # It is mandatory for head_dim to hence be an even number.
    # It is a 1D tensor which creates a sequence from 0 to head dim stepping each time by 2.

    inv_freq=1.0/(base**(idx/head_dim))
    # As we need to spin different pair of dimensions to spin at different speeds. 
    # This approach prevents repetition and maximises range with exponenetial declining.
    # The same can result in very fast to very slow decay speeds. Fastest is 1.

    pos=torch.arange(block_size).float()
    # Every value in the 1D tensor ranges from 0.0,1.0..................block_size.0-1.0

    angles=torch.outer(pos,inv_freq)
    # Multiplies every pos value with inv_freq. It is important to note that this outer multiplication multiplies 1 value with 1 number and so on and keeps the full 2D tensor table of results.
    # While dot product multiplies matching pair and then sums it into 1 single number requiring both vectors to be the same length.

    return torch.cos(angles),torch.sin(angles)

def apply_rope(x,cos,sin,start_pos=0):
    t=x.shape[2]
    cos1=cos[start_pos:t+start_pos].unsqueeze(0).unsqueeze(0)
    sin1=sin[start_pos:t+start_pos].unsqueeze(0).unsqueeze(0)
    # Take only the first t rows and inserting two size 1d at index 0 turning a 2D tensor to 4D tensor

    x,y=torch.chunk(x,2,dim= -1)
    # We do this to pair up dimensions so we can apply a 2D rotation across the feature vector without building a giant rotation matrix.
    # The same provides 2 benefits fast vectorized math and keeps memory access ckean and contiguous.

    x_rotated=x*cos1-y*sin1
    y_rotated=y*cos1+x*sin1
    # This performs a geometric rotation and is the heart of RoPE without changing the semantic meaning. Turning absolutist positions to relative distances.
    # The same is called norm preservation.
    # These lines also skip the hassle of creating a massive matmul making RoPE significantly faster.

    return torch.cat([x_rotated,y_rotated],dim= -1)
    # This glues both the x_rotated and y_rotated into a 32 number vector.

class CasualSelfAttention(nn.Module):
    def __init__(self,d_model,n_heads):
        super().__init__()

        if not d_model%n_heads==0:
            print("Can not continue as d_model is divisible by n_heads.")
            sys.exit(1)
        self.head_dim=d_model//n_heads
        if not self.head_dim%2==0:
            print("Can not continue as head_dim is not divisible by 2.(REQUIRED FOR RoPE.)")
            sys.exit(1)

        self.n_heads=n_heads
        self.d_model=d_model

        self.w_qkv=nn.Linear(d_model,3*d_model,bias=False)
        # This creates the QKV projection matrix which creates the queries,keys and value vector for each token. 
        # It takes each token embeddings and multiplies it by 3 stacked weight blocks w_q,w_k and w_v. 
        # This also saves on precious compute time as running a big matmul on a gpu is faster than running 3 seperate matmuls. 

        self.out_proj=nn.Linear(d_model,d_model,bias=False)
        # This creates the final output projection layer which mixes all the gathered information into a single unified matrix. 
    
    def forward(self,x,cos,sin,kv_cache=None,start_pos=0):
        B,T,C=x.shape
        # x has the shape B,t,d_model hence C==d_model. 
        
        qkv=self.w_qkv(x)
        q,k,v=torch.chunk(qkv,3,dim= -1)

        q=q.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        k=k.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        v=v.view(B,T,self.n_heads,self.head_dim).transpose(1,2)
        # Using .view() we split the large embedding dimension into smaller_independent chunks of size head_dim. 
        # This lets each attention head focus on a different type of relationship in parallel. 
        # By calling .tarnspose() we swap the positions of T and n_heads. By putting n_heads before T, the GPU can compute the attention scores across all batches and all heads simultaneously.

        q_tilted=apply_rope(q,cos,sin,start_pos)
        # print(f"q_tilted shape->{q_tilted.shape}")
        k_tilted=apply_rope(k,cos,sin,start_pos)

        # print(f"k_tilted shape->{k_tilted.shape}")
        # This implements our RoPE mechanism.
        # v is left unrotated becuase it carries the content being forward and not the address used for matching.

        len_q=q_tilted.shape[2]
        len_k=k_tilted.shape[2]

        if kv_cache is not None and len(kv_cache)>0:
            k_past,v_past=kv_cache
            k_tilted=torch.cat([k_past,k_tilted],dim=2)
            v=torch.cat([v_past,v],dim=2)
            len_k=k_tilted.shape[2]
            
        drop_p=0.1 if self.training else 0.0
        
        if len_k>len_q and len_q>1:
            grid=torch.ones(len_q,len_k,dtype=torch.bool,device=q_tilted.device)
            attn_mask=torch.tril(grid,diagonal=(len_k-len_q))
            # Diagonal is len__k-len_q as that represents the new tokens and only that needs to see the old tokens.

            attention_output=F.scaled_dot_product_attention(q_tilted,k_tilted,v,dropout_p=drop_p,attn_mask=attn_mask,is_causal=False) 

        else:
            attention_output=F.scaled_dot_product_attention(q_tilted,k_tilted,v,dropout_p=drop_p,is_causal=(T>1))
        # This line is the heart of the entire program and implements casual scaled dot product attention.
        # Note- This automatically enables FlashAttention-2 or Memory-Efficient Attention.    

        out=self.out_proj(attention_output.transpose(2,1).contiguous().view(B,T,C))
        
        if kv_cache is not None:
            return out,(k_tilted,v)
        else:
            return out
        # We swap back the position of T and n_heads so each token outputs sit side by side again. 
        # .contiguous() packs the memory cleanly so that .view(B, T, C) can concatenate all n_heads * head_dim slices back into one C = d_model vector per token.


class MLP(nn.Module):
    # MLP runs independently on each tokens d_model vector to transform and store knowledge.
    def __init__(self,d_model):
        super().__init__()

        self.expansion_layer=nn.Linear(d_model,d_model*4,bias=False)
        # Projects each tokens embedding vector into a much larger space which expands into a higher D giving more "room" to disentangle complex features and store factual knowledge.
        # The 4x isnt mandatory its just a rule of thumb popularized by the orginal transformer paper.
        # This part needs my further experimentation to find the sweet spot for my model. 
        self.activation_layer=nn.GELU()
        # Applies the gaussian error linear unit.
        # This allows positive values through while softly gating negative values which helps the model learn complex patterns.
        # Also subjected to experimentation on whether to stick with GELU or switch to SwiGLU.
        self.contraction_layer=nn.Linear(4*d_model,d_model,bias=False)
        # Compresses the 4× expanded representation back down to the original d_model size.
        self.drop=nn.Dropout(0.1)

    def forward(self,x):
        x=self.contraction_layer(self.activation_layer(self.expansion_layer(x)))
        return self.drop(x)


class Block(nn.Module):
    def __init__(self,d_model,n_heads):
        super().__init__()

        self.ln1=nn.RMSNorm(d_model)
        self.ln2=nn.RMSNorm(d_model)

        self.mlp=MLP(d_model)
        self.attention=CasualSelfAttention(d_model,n_heads)

    def forward(self,x,cos,sin,kv_cache=None,start_pos=0):
        if kv_cache is None:
            x=x+self.attention(self.ln1(x),cos,sin)
            
            x=x+self.mlp(self.ln2(x))

            return x
        else:
            attn_out,new_kv=self.attention(self.ln1(x),cos,sin,kv_cache=kv_cache,start_pos=start_pos)
            x=x+attn_out
            x=x+self.mlp(self.ln2(x))
            return x,new_kv

class SLM(nn.Module):
    def _init_weights(self, module):
        if isinstance(module,nn.Linear):
            torch.nn.init.normal_(module.weight,mean=0.0,std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module,nn.Embedding):
            torch.nn.init.normal_(module.weight,mean=0.0,std=0.02)
    def __init__(self,vocab_size,d_model,block_size,n_heads,n_layers):
        super().__init__()
        # This initializes the pytorch base (torch.nn.Module)

        self.token_embedding=nn.Embedding(vocab_size,d_model)
        self.drop=nn.Dropout(0.1)
        # This is our E(Embedding matrix) it is of vocab_size*d_model size filled with gaussian values.
        # Its role is to act as a lookup table for our embeddings corresponding to token IDs or vocaublary indices.

        cos,sin=precompute_rope(block_size,d_model//n_heads,base=10000.0)

        self.register_buffer("cos",cos)
        self.register_buffer("sin",sin)

        self.blocks=nn.ModuleList(Block(d_model,n_heads) for _ in range(n_layers))

        self.ln_f=nn.RMSNorm(d_model)

        self.lm_head=nn.Linear(d_model,vocab_size,bias=False)
        # This line assigns the full list of logit to each input token. As a token is not represented as it but as a list of vectors coming from the Embedding Matrix.
        # When the layer runs, it computes the dot product between your current token's hidden state vector and every single word's profile in that matrix.
        # bias=False saves memory and keeps the layer symmetric with the input embedding layer.
        # Its role is to act as a reverse lookup to produce logits.

        self.lm_head.weight=self.token_embedding.weight
        # We tie these weights together to drop memory usage and ensure a better and faster learning.(weight tying)

        self.apply(self._init_weights)

        for name,param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("contraction_layer.weight"):
                torch.nn.init.normal_(param,mean=0.0,std=0.02/math.sqrt(2*n_layers))

    def forward(self,idx,kv_caches=None,start_pos=0):
        # This function must be named forward as it is hardcoded in the PyTorchs internal layers to be named the same
        
        x=self.drop(self.token_embedding(idx))

        if kv_caches is None:   
            for block in self.blocks:
                x=block(x,self.cos,self.sin)
            x=self.ln_f(x)
            logits=self.lm_head(x)
            return logits

        new_kv_cache=[]
        
        for i,block in enumerate(self.blocks):
            if len(kv_caches)>0:
                layer_cache=kv_caches[i]
            else:
                layer_cache=()
            x,new_kv=block(x,self.cos,self.sin,kv_cache=layer_cache,start_pos=start_pos)
            new_kv_cache.append(new_kv)

        x=self.ln_f(x)
        logits=self.lm_head(x)            
        return logits,new_kv_cache


if  __name__=="__main__":

    block_size=64
    n_heads=4
    d_model=64
    n_layers=2
    batch_size=2

    vocab_size=9216

    device="cuda" if torch.cuda.is_available() else "cpu"
    model=SLM(vocab_size=vocab_size,d_model=d_model,block_size=block_size,n_heads=n_heads,n_layers=n_layers).to(device)

    from dataset_reader import get_batch
    input_batch,target_batch=get_batch("train", batch_size=batch_size, block_size=block_size, device=device)

    logits=model(input_batch)
    print(logits.shape)