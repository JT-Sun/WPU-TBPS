import torch
import torch.distributed as dist

from models.aptm import objective
from train_tools import mlm, tokenize


def train(model, loader, optimizer, tokenizer, device, scheduler, config, scaler):
    model.train()
    pretrain = config['dataset'] == 'gene'
    running = {}
    for batch in loader:
        if pretrain:
            image, caption, pid = batch
        else:
            image, other, caption, weak_caption, aug_caption, pid = batch

        def encode(sentences):
            return tokenize(tokenizer, sentences, config['max_tokens'])

        def move(tensors):
            return tuple(t.to(device, non_blocking=True) for t in tensors)

        text = encode(caption)
        masked = mlm(text, tokenizer, config)
        kwargs = {}
        if not pretrain:
            kwargs['weak_image'] = other.to(device, non_blocking=True)
            kwargs['weak_text'] = move(encode(weak_caption))
            if config['eda_weight']:
                kwargs['eda'] = move(encode(aug_caption))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            parts = model(image.to(device), move(text), pid.to(device), move(masked), **kwargs)
            loss = sum(parts.values()) if pretrain else objective(parts, config['alpha'], config['beta'])
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training objective')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous:
            scheduler.step()
        for key, value in dict(parts, total=loss).items():
            running[key] = running.get(key, 0) + value.detach().float()
    means = torch.stack(list(running.values())) / len(loader)
    if dist.is_initialized():
        dist.all_reduce(means)
        means /= dist.get_world_size()
    return dict(zip(running, means.tolist()))
