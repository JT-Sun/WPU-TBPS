"""APTM-compatible task shortcuts for single-node runs."""
import argparse
import os
import re
import subprocess
import sys


def run():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--task', required=True, choices=['itr_cuhk', 'itr_icfg', 'itr_rstp', 'itr_gene'])
    parser.add_argument('--dist', default='f1', help='f1, f2, f4, f8 or gpuN')
    parser.add_argument('--config')
    args, extra = parser.parse_known_args()
    config = args.config or 'configs/Retrieval_' + args.task[4:] + '.yaml'
    command = [sys.executable]
    if re.fullmatch(r'gpu\d+', args.dist):
        os.environ['CUDA_VISIBLE_DEVICES'] = args.dist[3:]
    elif re.fullmatch(r'f[1-9]\d*', args.dist):
        if args.dist != 'f1':
            command += ['-m', 'torch.distributed.run', '--master_addr', '127.0.0.1',
                        '--master_port', os.getenv('MASTER_PORT', '29500'), '--nproc_per_node', args.dist[1:]]
    else:
        parser.error('Use fN for N processes or gpuN for a specific GPU')
    subprocess.run(command + ['Retrieval.py', '--task', args.task, '--config', config] + extra, check=True)


if __name__ == '__main__':
    run()
