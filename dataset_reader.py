import numpy as np
from pathlib import Path
import torch

path_to_train=Path(__file__).resolve().parent/"tokenizer_core"/"train.bin"
path_to_val=Path(__file__).resolve().parent/"tokenizer_core"/"val.bin"

train_data=np.memmap(path_to_train,dtype="<u2",mode="r")
val_data=np.memmap(path_to_val,dtype="<u2",mode="r")

def get_batch(split,batch_size,block_size,device):
    if split=="train":
        data=train_data
    else:
        data=val_data
    ix=torch.randint(0,len(data)-block_size,(batch_size,))
    x_rows=[]
    y_rows=[]
    for start in ix:
        i=int(start)
        x_row=torch.from_numpy(data[i:block_size+i].astype(np.int64))
        y_row=torch.from_numpy(data[i+1:block_size+i+1].astype(np.int64))
        # y is the target here.
        x_rows.append(x_row)
        y_rows.append(y_row)

    x=torch.stack(x_rows).to(device)
    y=torch.stack(y_rows).to(device)
    return x,y

if __name__=="__main__":
    block_size=128
    batch_size=32
    print("DATASET_READER\n")
    device="cuda" if torch.cuda.is_available() else "cpu"
    input_batch,target_batch=get_batch("train", batch_size=batch_size, block_size=block_size, device=device)