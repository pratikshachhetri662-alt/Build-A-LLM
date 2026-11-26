import torch, tiktoken
from train import Model, generate

def main():
    torch.set_num_threads(2)
    ck=torch.load('model_checkpoint.pt',map_location='cpu',weights_only=True)
    vocab=ck['vocab']; model=Model(len(vocab),ck['context']); model.load_state_dict(ck['model'])
    enc=tiktoken.get_encoding('o200k_base'); prompt='The sky is'
    missing=set(enc.encode_ordinary(prompt))-set(vocab)
    with open('sky_completions.txt','w',encoding='utf-8') as f:
        if missing:
            msg=f'Cannot generate: prompt contains unseen token IDs {sorted(missing)}'; print(msg); f.write(msg+'\n'); return
        for i in range(100):
            result=generate(model,prompt,vocab,enc,seed=42+i); f.write(f'{i+1}. {result}\n'); print(i+1,result)
if __name__=='__main__': main()
