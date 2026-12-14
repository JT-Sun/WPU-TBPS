"""Two-stage APTM text-to-image evaluation on the full gallery."""
import torch
import torch.distributed as dist
from torch.nn.functional import normalize

from train_tools import tokenize


def minmax(x):
    return (x - x.min()) / (x.max() - x.min()).clamp_min(1e-12)


def mAP(scores, g_pids, q_pids):
    gallery = torch.as_tensor(g_pids)
    queries = torch.as_tensor(q_pids)
    if scores.shape != (len(queries), len(gallery)) or not len(queries):
        raise ValueError('Expected one score for every query and gallery item')
    hits, ap = [], []
    positions = torch.arange(1, len(gallery) + 1)
    for start in range(0, len(queries), 128):
        rank = scores[start:start + 128].cpu().argsort(1, descending=True)
        match = gallery[rank].eq(queries[start:start + 128, None])
        if not match.any(1).all():
            raise ValueError('Query without a matching gallery identity')
        precision = match.cumsum(1) / positions
        ap.append((precision * match).sum(1) / match.sum(1))
        hits.append(torch.stack([match[:, :k].any(1) for k in (1, 5, 10)], 1))
    recalls = torch.cat(hits).float().mean(0) * 100
    return dict(zip(('R@1', 'R@5', 'R@10', 'mAP'),
                    [*recalls.tolist(), torch.cat(ap).mean().item() * 100]))


@torch.no_grad()
def evaluation(model, loader, tokenizer, device, config):
    model.eval()
    data = loader.dataset
    features, tokens = [], []
    for image, _ in loader:
        x, _ = model.get_vision_embeds(image.to(device))
        features.append(normalize(model.vision_proj(x[:, 0]).float(), dim=1))
        tokens.append(x.cpu())
    gallery = torch.cat(features)
    bank = torch.cat(tokens)
    del tokens
    nq, ng = len(data.text), len(gallery)
    distributed = dist.is_initialized()
    world = dist.get_world_size() if distributed else 1
    rank = dist.get_rank() if distributed else 0
    start, stop = nq * rank // world, nq * (rank + 1) // world
    sim = torch.zeros(nq, ng, device=device)
    itm = torch.zeros_like(sim)
    bs = config['batch_size_test_text']
    k = min(config['k_test'], ng)
    for first in range(start, stop, bs):
        subset = data.text[first:min(first + bs, stop)]
        ids, att = tokenize(tokenizer, subset, config['max_tokens'])
        att = att.to(device)
        y = model.get_text_embeds(ids.to(device), att)
        sims = normalize(model.text_proj(y[:, 0]).float(), dim=1) @ gallery.T
        sim[first:first + len(subset)] = sims
        candidates = sims.topk(k, 1).indices.cpu()
        for j, indices in enumerate(candidates):
            x = bank[indices].to(device)
            mask = x.new_ones(x.shape[:2], dtype=torch.long)
            fused = model.get_cross_embeds(x, mask, y[j].expand(k, -1, -1), att[j].expand(k, -1))
            score = model.itm_head(fused[:, 0])[:, 1].float()
            itm[first + j] = score.min()
            itm[first + j, indices.to(device)] = score
    # Every query has exactly one owner. Merge before global normalization.
    if distributed:
        dist.all_reduce(sim)
        dist.all_reduce(itm)
    scores = minmax(itm) + config['lambda_itc'] * minmax(sim)
    return mAP(scores.cpu(), data.g_pids, data.q_pids)
