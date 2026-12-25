from inference import BPETokenizer,load_model,generate
import torch

def take_input():
    user_input=input("\n\nYou: ")
    return user_input

device="cuda" if torch.cuda.is_available() else "cpu"
tokenizer=BPETokenizer("tokenizer_core/merges.bin")
model,config=load_model("models/best_model.pt", device)

def ask_temperature()->int:
    while True:
        temperature=input("Please input the temperature for the model--").strip()
        try:
            input_temp=float(temperature)
            while True:
                if input_temp<0.0:
                    print("Temperature must be greater than or equal to 0\n")
                    temperature=input("Please input the temperature for the model--").strip()
                else:
                    break
            print(f"Your chosen temperature for model is: {input_temp}.")
            while True:
                surity_check=input(f"Are you sure u want to have temperature={input_temp}? (y/n) ").lower().strip()
                if surity_check in ("y","yes"):
                    return input_temp
                elif surity_check in ("n","no"):
                    break
                else:
                    print("Invalid input.Please enter 'y' or 'n'\n")
        except ValueError:
            print("Please input a valid time limit.")

if __name__=="__main__":
    print("\nNN_GPT\n")
    temperature=ask_temperature()
    repitition_penalty=1.12
    while True:
        user_input=take_input()
        for chunk in generate(model,tokenizer,user_input,device,config,temperature=temperature,repetition_penalty=repitition_penalty):
            print(chunk,end="",flush=True)