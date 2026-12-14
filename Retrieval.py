"""Single-process or torchrun entry point."""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import BertTokenizer

from dataset import create_dataset
from models.model_retrieval import APTM_Retrieval, APTM_Retrieval_uncertainty_ijnew
from reTools import evaluation
from trains import train, train_attr, train_uncertainty_ijnew


def schedule(config, steps):
    total = steps * config['epochs']
    warm = min(total - 1, config.get('warmup_steps', steps * config.get('warmup_epochs', 0)))
    floor = config['min_lr'] / config['lr']

    def scale(step):
        if step < warm:
            ratio = (step + 1) / warm
        else:
            ratio = max(0, (total - step) / (total - warm))
        return floor + (1 - floor) * ratio

    return scale


def load_checkpoint(model, path, evaluate):
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {k.removeprefix('module.'): v for k, v in state.get('model', state).items()}
    if 'log_gamma1' in state:
        state['log_gamma'] = state.pop('log_gamma1').reshape(())
    if not evaluate:
        state.setdefault('log_gamma', model.log_gamma.detach())
    model.load_state_dict(state, strict=True)


def main(args):
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if cfg.get('mining', 'topk') != 'topk':
        raise ValueError('This release uses Top-K GITM. Remove the obsolete mining setting to continue.')
    for key in ('alpha', 'beta', 'gitm_k', 'u_reduction', 'weak_sampling'):
        value = getattr(args, key)
        if value is not None:
            if cfg['dataset'] == 'gene':
                raise ValueError(f'{key} is a fine-tuning option')
            cfg[key] = value
    if args.task and args.task != 'itr_' + cfg['dataset']:
        raise ValueError('Task does not match dataset in config')
    if args.evaluate and (not args.checkpoint or cfg['dataset'] == 'gene'):
        raise ValueError('Evaluation requires a retrieval config and fine-tuned checkpoint')
    rank, world = int(os.getenv('RANK', 0)), int(os.getenv('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.getenv('LOCAL_RANK', 0))) if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if args.bs > 0:
        if args.bs % world:
            raise ValueError('Global --bs must be divisible by world size')
        cfg['batch_size_train'] = args.bs // world
    if args.epo > 0:
        cfg['epochs'] = args.epo

    data = create_dataset(cfg, evaluate=args.evaluate)
    sampler = DistributedSampler(data, seed=args.seed) if world > 1 and not args.evaluate else None
    loader = DataLoader(data, batch_size=cfg['batch_size_test' if args.evaluate else 'batch_size_train'],
                        sampler=sampler, shuffle=sampler is None and not args.evaluate,
                        num_workers=args.workers, pin_memory=device.type == 'cuda', drop_last=not args.evaluate)
    if not len(loader):
        raise ValueError('Empty loader. Check the annotations and batch size.')
    out = Path(args.output_dir)
    if not rank:
        out.mkdir(parents=True, exist_ok=True)
    tokenizer = BertTokenizer.from_pretrained(cfg['text_encoder'])
    if cfg['dataset'] == 'gene':
        model = APTM_Retrieval(cfg, pretrained=not args.checkpoint)
    else:
        model = APTM_Retrieval_uncertainty_ijnew(
            config=cfg, tokenizer=tokenizer, pretrained=not args.checkpoint)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, args.evaluate)
    model.to(device)
    if not rank:
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    if args.evaluate:
        metrics = evaluation(model, loader, tokenizer, device, cfg)
        if not rank:
            print(metrics, flush=True)
            (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
        return

    network = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None) if world > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(cfg, len(loader)))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda' and not args.fp32)
    for epoch in range(cfg['epochs']):
        if sampler is not None:
            sampler.set_epoch(epoch)
        if cfg['dataset'] != 'gene':
            stats = train_uncertainty_ijnew(network, loader, optimizer, tokenizer, epoch,
                                            device, scheduler, cfg, scaler=scaler)
        elif cfg.get('attr'):
            stats = train_attr(network, loader, optimizer, tokenizer, epoch,
                               device, scheduler, cfg, scaler=scaler)
        else:
            stats = train(network, loader, optimizer, tokenizer, device, scheduler, cfg, scaler)
        if not rank:
            settings = {k: cfg[k] for k in ('gitm_k', 'alpha', 'beta', 'u_reduction',
                                            'weak_sampling', 'attr', 't', 'LabelSmooth') if k in cfg}
            record = json.dumps(dict(epoch=epoch + 1, settings=settings, **stats))
            print(record, flush=True)
            with open(out / 'train.jsonl', 'a', encoding='utf-8') as f:
                f.write(record + '\n')
            torch.save({'model': model.state_dict(), 'epoch': epoch + 1, 'config': cfg},
                       out / 'checkpoint_last.tmp')
            (out / 'checkpoint_last.tmp').replace(out / 'checkpoint_last.pth')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--task')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--bs', type=int, default=-1, help='Global batch size override')
    parser.add_argument('--epo', type=int, default=-1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--alpha', type=float, help='UITC weight (Table 11 uses 0.1)')
    parser.add_argument('--beta', type=float, help='Weight on the sum of both GITM terms')
    parser.add_argument('--weak_sampling', choices=['annotation', 'view'])
    parser.add_argument('--gitm_k', type=int, choices=[1, 2])
    parser.add_argument('--u_reduction', choices=['pair', 'batch'])
    parser.add_argument('--fp32', action='store_true')
    try:
        main(parser.parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
