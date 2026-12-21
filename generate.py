from inference import BPETokenizer,load_model,generate
import torch

def take_input():
    user_input=input("\n\nYou: ")
    return user_input

device="cuda" if torch.cuda.is_available() else "cpu"
tokenizer=BPETokenizer("tokenizer_core/merges.bin")
model,config=load_model("checkpoints/best_model.pt", device)

while True:
    user_input=take_input()
    for chunk in generate(model,tokenizer,user_input,device,config):
        print(chunk,end="",flush=True)