import numpy as np
from pathlib import Path
import torch

path_to_train=Path(__file__).resolve().parent/"tokenizer_core"/"train.bin"
path_to_val=Path(__file__).resolve().parent/"tokenizer_core"/"val.bin"

train_data=np.memmap(path_to_train,dtype="<u2",mode="r")
val_data=np.memmap(path_to_val,dtype="<u2",mode="r")
# This maps the the binary file on your hard drive as if they were in-memory NumPy arrays. This is done as datasets are often too large to fit into system RAM; memory-mapping only reads the tiny slices we request.
# dtype being <u2 tells numpy that the format is little-endian
# Its basically a format which stores every multi byte token ID with the smallest byte first. 

def get_batch(split,batch_size,block_size,device):
    if split=="train":
        data=train_data
    else:
        data=val_data
    ix=torch.randint(0,len(data)-block_size,(batch_size,))
    # this line is the very heart of the program it picks random starting positions of batch size across data
    # len(data)-block_size prevents the slice from running past the very end of the file

    x_rows=[]
    # tracks input sequences.
    y_rows=[]
    # tracks target sequences

    for start in ix:
        i=int(start)
        x_row=torch.from_numpy(data[i:block_size+i].astype(np.int64))
        # slices the block_size tokens starting at i which forms the input the model acts on. 

        y_row=torch.from_numpy(data[i+1:block_size+i+1].astype(np.int64))
        # y is the target here. In text generation there is no clear target as in 0/1 like in single sigmoid neurons. 
        # the target is actually the next token itself as it is the target the model needs to predict and thats why it is shifted 1 place to the right.
        
        x_rows.append(x_row)
        y_rows.append(y_row)

    x=torch.stack(x_rows).to(device)
    # stacks the list of 1d tensors x_rows and y_rows to a 2d matrix with the shape (batch_size,block_size) which forms the input batch for our model brain. 
    y=torch.stack(y_rows).to(device)
    # this forms the target_batch for our model. it acts as the ground-truth answer key used strictly to calculate the training loss and tell the optimizer how to update the model's weights—its never fed into the model itself.
    return x,y

if __name__=="__main__":
    block_size=128
    batch_size=32
    print("DATASET_READER\n")
    device="cuda" if torch.cuda.is_available() else "cpu"
    input_batch,target_batch=get_batch("train", batch_size=batch_size, block_size=block_size, device=device)