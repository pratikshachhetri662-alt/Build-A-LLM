import time, re, json, codecs
from pathlib import Path
import torch
from torch import nn
import tiktoken
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class Model(nn.Module):
    def __init__(self, vocab, context=64):
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(vocab, 64)
        self.pos = nn.Embedding(context, 64)
        self.layers = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, dropout=0, batch_first=True), 2)
        self.head = nn.Linear(64, vocab)
    def forward(self, x):
        n = x.size(1)
        h = self.emb(x) + self.pos(torch.arange(n, device=x.device))
        mask = torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
        return self.head(self.layers(h, mask=mask))

@torch.no_grad()
def generate(model, prompt, vocab, enc, seed=42, length=30, stream=False):
    lookup = {v:i for i,v in enumerate(vocab)}
    ids = [lookup[t] for t in enc.encode_ordinary(prompt)]
    rng = torch.Generator().manual_seed(seed)
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    parts = [prompt]
    if stream: print(prompt, end='', flush=True)
    model.eval()
    for _ in range(length):
        logits = model(torch.tensor([ids[-model.context:]]))[0,-1]
        token = torch.multinomial(logits.softmax(-1),1,generator=rng).item()
        ids.append(token)
        piece = decoder.decode(enc.decode_single_token_bytes(vocab[token]))
        parts.append(piece)
        if stream: print(piece,end='',flush=True)
    tail = decoder.decode(b'',final=True)
    parts.append(tail)
    if stream: print(tail,flush=True)
    return ''.join(parts)

def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    enc = tiktoken.get_encoding('o200k_base')
    corpus = Path('fineweb_corpus.txt').read_text(encoding='utf-8')
    expected = enc.encode_ordinary(corpus)
    path = Path('fineweb_tokens.txt')
    raw = path.read_text(encoding='utf-8').strip() if path.exists() else ''
    supplied = [int(x) for x in re.findall(r'\d+',raw)] if re.fullmatch(r'[\d,\s\[\]]+',raw) else []
    if supplied != expected:
        print('Token IDs differ or are invalid; regenerating from corpus.')
        path.write_text(', '.join(map(str,expected)),encoding='utf-8')
    else: print('Token IDs match corpus exactly.')
    vocab = sorted(set(expected)); lookup = {v:i for i,v in enumerate(vocab)}
    data = torch.tensor([lookup[t] for t in expected])
    model = Model(len(vocab)); opt = torch.optim.AdamW(model.parameters(),lr=0.002)
    context = min(64,len(data)-1)
    if context < 2: raise ValueError('Corpus too short')
    prompt = next((p for p in ['The','I','It','This'] if all(t in lookup for t in enc.encode_ordinary(p))),None)
    if prompt is None: raise ValueError('No supported sample prompt')
    steps=[]; losses=[]
    with open('training_log.txt','w') as log, open('generated_samples.txt','w',encoding='utf-8') as samples:
        def sample(label):
            print('\n'+label)
            result=generate(model,prompt,vocab,enc,stream=True)
            samples.write(label+'\n'+result+'\n\n'); samples.flush()
        sample('Before training')
        header='step | loss | elapsed time | tokens/second'
        print(header); log.write(header+'\n')
        start=time.monotonic(); step=0
        while time.monotonic()-start < 60:
            model.train(); step+=1
            starts=torch.randint(0,len(data)-context,(8,))
            x=torch.stack([data[i:i+context] for i in starts]); y=torch.stack([data[i+1:i+context+1] for i in starts])
            opt.zero_grad(); loss=nn.functional.cross_entropy(model(x).flatten(0,1),y.flatten()); loss.backward(); opt.step()
            elapsed=time.monotonic()-start
            line=f'{step} | {loss.item():.6f} | {elapsed:.2f}s | {step*8*context/elapsed:.1f}'
            print(line,flush=True); log.write(line+'\n'); log.flush(); steps.append(step); losses.append(loss.item())
            if step%20==0: sample(f'Step {step}')
        sample('After training')
    torch.save({'model':model.state_dict(),'vocab':vocab,'context':model.context},'model_checkpoint.pt')
    plt.plot(steps,losses); plt.xlabel('Update'); plt.ylabel('Training loss'); plt.tight_layout(); plt.savefig('loss_plot.png'); plt.close()

if __name__=='__main__': main()
