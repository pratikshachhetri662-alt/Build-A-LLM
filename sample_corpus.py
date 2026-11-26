import re
from collections import Counter
from pathlib import Path
import torch
import tiktoken
from train import Model, generate


def main():
    torch.set_num_threads(2)
    ck = torch.load('model_checkpoint.pt', map_location='cpu', weights_only=True)
    vocab = ck['vocab']
    known = set(vocab)
    model = Model(len(vocab), ck['context'])
    model.load_state_dict(ck['model'])
    enc = tiktoken.get_encoding('o200k_base')
    corpus = Path('fineweb_corpus.txt').read_text(encoding='utf-8')
    candidates = []
    for sentence in re.split(r'(?<=[.!?])\s+', corpus):
        sentence = sentence.strip()
        words = list(re.finditer(r'\S+', sentence))
        if not 5 <= len(words) <= 25 or not re.match(r'[A-Z]', sentence) or not sentence.endswith(('.', '!', '?')):
            continue
        prompt = sentence[:words[2].end()]
        ids = enc.encode_ordinary(prompt)
        if sentence in corpus and ids and set(ids) <= known:
            candidates.append((sentence, prompt))
    if not candidates:
        raise ValueError('No suitable sentence with a supported opening found.')
    counts = Counter(p for _, p in candidates)
    sentence, prompt = max(candidates, key=lambda pair: (counts[pair[1]], -len(pair[0])))
    with open('corpus_completions.txt', 'w', encoding='utf-8') as f:
        header = f'Chosen sentence: {sentence}\nBeginning: {prompt}\nToken IDs: {enc.encode_ordinary(prompt)}\nAll prompt tokens in saved vocabulary: True\n\n'
        f.write(header)
        print(header, flush=True)
        for i in range(100):
            result = generate(model, prompt, vocab, enc, seed=42+i, length=30)
            line = f'{i+1}. {result}'
            f.write(line+'\n'); f.flush()
            print(line, flush=True)


if __name__ == '__main__':
    main()
