from functools import partial

import torch
import torch.distributed as dist

from dataset.attributes import ATTRIBUTE_PROMPTS
from models.aptm import objective
from train_tools import mlm, tokenize


def attribute_step(model, batch, tokenizer, device, config, prompts):
    """APTM pretraining with 27 attribute targets and 54 paired prompts."""
    image, captions, idx, label = batch
    text = tokenize(tokenizer, captions, config['max_tokens'])
    parts = model(image.to(device), move(text, device), idx.to(device),
                  move(mlm(text, tokenizer, config), device),
                  prompts=move(prompts, device),
                  prompt_masks=move(mlm(prompts, tokenizer, config), device),
                  label=label.to(device))
    loss = parts['itc'] + parts['itm'] + parts['mlm'] + config['t'] * parts['attr']
    return parts, loss


def move(tensors, device):
    return tuple(t.to(device, non_blocking=True) for t in tensors)


def weak_pair_step(model, batch, tokenizer, device, config):
    image, other, captions, weak, aug, idx = batch
    text = tokenize(tokenizer, captions, config['max_tokens'])
    weak_text = tokenize(tokenizer, weak, config['max_tokens'])
    eda = (None, None)
    if config['eda_weight']:
        eda = move(tokenize(tokenizer, aug, config['max_tokens']), device)
    masks = mlm(text, tokenizer, config)
    parts = model(image.to(device), other.to(device), *move(text, device), *move(weak_text, device),
                  *move(masks, device), idx=idx.to(device), text_ids_eda=eda[0],
                  text_atts_eda=eda[1], return_parts=True)
    return parts, objective(parts, config['alpha'], config['beta'])


def paired_step(model, batch, tokenizer, device, config):
    image, captions, pid = batch
    text = tokenize(tokenizer, captions, config['max_tokens'])
    parts = model(image.to(device), move(text, device), pid.to(device),
                  move(mlm(text, tokenizer, config), device))
    return parts, sum(parts.values())


def _train_epoch(step, model, loader, optimizer, tokenizer, device, scheduler, config, scaler):
    model.train()
    if scaler is None:
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda')
    running = {}
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            parts, loss = step(model, batch, tokenizer, device, config)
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


def train(model, loader, optimizer, tokenizer, device, scheduler, config, scaler):
    """Paired pretraining without attributes."""
    return _train_epoch(paired_step, model, loader, optimizer, tokenizer, device, scheduler, config, scaler)


def train_attr(model, data_loader, optimizer, tokenizer, epoch, device, scheduler, config, *, scaler=None):
    """Pretrain with MALS attributes, reusing the prompt tokens within the epoch."""
    prompts = tokenize(tokenizer, ATTRIBUTE_PROMPTS, config['max_tokens'], padding='longest')
    step = partial(attribute_step, prompts=prompts)
    return _train_epoch(step, model, data_loader, optimizer, tokenizer, device, scheduler, config, scaler)


def train_uncertainty_ijnew(model, data_loader, optimizer, tokenizer, epoch, device, scheduler,
                            config, *, scaler=None):
    """Fine-tune on the six-field weak-pair loader with native PyTorch AMP."""
    return _train_epoch(weak_pair_step, model, data_loader, optimizer, tokenizer, device,
                        scheduler, config, scaler)
