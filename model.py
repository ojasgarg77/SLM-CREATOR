import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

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

def apply_rope(x,cos,sin):
    t=x.shape[2]
    cos1=cos[:t].unsqueeze(0).unsqueeze(0)
    sin1=sin[:t].unsqueeze(0).unsqueeze(0)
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


class SLM(nn.Module):
    def __init__(self,vocab_size,d_model,block_size):
        super().__init__()
        # This initializes the pytorch base (torch.nn.Module)

        self.token_embedding=nn.Embedding(vocab_size,d_model)
        # This is our E(Embedding matrix) it is of vocab_size*d_model size filled with gaussian values.
        # Its role is to act as a lookup table for our embeddings corresponding to token IDs or vocaublary indices.

        self.lm_head=nn.Linear(d_model,vocab_size,bias=False)
        # This line assigns the full list of logit to each input token. As a token is not represented as it but as a list of vectors coming from the Embedding Matrix.
        # When the layer runs, it computes the dot product between your current token's hidden state vector and every single word's profile in that matrix.
        # bias=False saves memory and keeps the layer symmetric with the input embedding layer.
        # Its role is to act as a reverse lookup to produce logits.

        self.lm_head.weight=self.token_embedding.weight
        # We tie these weights together to drop memory usage and ensure a better and faster learning.(weight tying)

    def forward(self,idx):
        # This function must be named forward as it is hardcoded in the PyTorchs internal layers to be named the same.
           
        x=self.token_embedding(idx)
        logits=self.lm_head(x)
        return logits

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
    
    def forward(self,x,cos,sin):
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

        q_tilted=apply_rope(q,cos,sin)
        k_tilted=apply_rope(k,cos,sin)

        attention_output=F.scaled_dot_product_attention(q_tilted,k_tilted,v,is_causal=True)

        return self.out_proj(attention_output.transpose(2,1).contiguous().view(B,T,C))


if  __name__=="__main__":
    block_size=128
    n_heads=4
    d_model=128
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=SLM(vocab_size=9216,d_model=128,block_size=128).to(device)

    from dataset_reader import get_batch
    input_batch,target_batch=get_batch("train", batch_size=32, block_size=128, device=device)

    logits=model(input_batch)
    head_dim=d_model//n_heads
    cos,sin=precompute_rope(block_size, head_dim, base=10000.0)
    cos=cos.to(device)
    sin=sin.to(device)

    attention_output=CasualSelfAttention(d_model,n_heads).to(device)
    dummy_tensor=torch.randn(32,128,128,device=device)
    output=attention_output(dummy_tensor,cos,sin)
    print(output.shape)