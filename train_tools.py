"""WordPiece masking with APTM's short spans and 80/10/10 replacement."""
import random

import torch


def tokenize(tokenizer, texts, length, padding='max_length'):
    tokens = tokenizer(list(texts), padding=padding, truncation=True,
                       max_length=length, return_tensors='pt')
    return tokens.input_ids, tokens.attention_mask


def mlm(text, tokenizer, config):
    ids, attention = text
    out = ids.clone()
    pos = ids.new_zeros((len(ids), config['max_masks']))
    labels = torch.full_like(pos, -100)
    for row, n in enumerate(attention.sum(1).tolist()):
        words = tokenizer.convert_ids_to_tokens(ids[row, :n].tolist())
        spans = []
        for i in range(1, n - 1):
            if words[i].startswith('##') and spans:
                spans[-1].append(i)
            else:
                spans.append([i])
        if not spans:
            raise ValueError('MLM needs at least one caption token')
        target = min(config['max_masks'], max(1, round((n - 2) * config['mask_prob'])))
        selected = set()
        for i in random.sample(range(len(spans)), len(spans)):
            length = random.randint(2, 3) if random.random() < 0.2 else 1
            for span in spans[i:i + length]:
                selected.update(span)
            if len(selected) >= target:
                break
        for j, index in enumerate(sorted(selected)[:target]):
            pos[row, j] = index
            labels[row, j] = ids[row, index]
            p = random.random()
            if p < 0.8:
                out[row, index] = tokenizer.mask_token_id
            elif p < 0.9:
                out[row, index] = random.randrange(tokenizer.vocab_size)
    return out, pos, labels
