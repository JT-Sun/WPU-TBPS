"""APTM annotations use image_id for person identity and image for the view."""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


def annotations(files):
    for path in files:
        with open(path, encoding='utf-8') as source:
            for row in json.load(source):
                captions = row['caption']
                if isinstance(captions, str):
                    captions = [captions]
                for caption in captions:
                    yield row['image'], row['image_id'], caption


def pre_caption(text, config):
    if config['dataset'] in ('icfg', 'rstp'):
        text = re.sub('[^0-9a-z]+', ' ', text.lower())
    result = ' '.join(text.split()[:config['max_words']])
    if not result:
        raise ValueError('Empty caption after preprocessing')
    return result


class RetrievalDataset(Dataset):
    def __init__(self, config, transform):
        self.root = Path(config['image_root'])
        self.config = config
        self.transform = transform

    def load(self, name):
        with Image.open(self.root / name) as im:
            return self.transform(im.convert('RGB'))


class re_train_dataset(RetrievalDataset):
    def __init__(self, config, transform):
        super().__init__(config, transform)
        self.ann = list(annotations(config['train_file']))
        self.weak = config['dataset'] != 'gene'
        self.groups = defaultdict(list)
        self.ids = {}
        for i, (_, pid, _) in enumerate(self.ann):
            self.ids.setdefault(pid, len(self.ids))
            if self.weak:
                self.groups[pid].append(i)

    def __len__(self):
        return len(self.ann)

    def weak_index(self, index):
        path, pid, _ = self.ann[index]
        candidates = [j for j in self.groups[pid] if self.ann[j][0] != path]
        if not candidates:
            candidates = [j for j in self.groups[pid] if j != index]
        return random.choice(candidates) if candidates else index

    def __getitem__(self, index):
        path, pid, raw = self.ann[index]
        image = self.load(path)
        text = pre_caption(raw, self.config)
        if not self.weak:
            return image, text, self.ids[pid]

        j = self.weak_index(index)
        other, _, caption = self.ann[j]
        weak_image = self.load(other) if j != index else image
        weak_text = pre_caption(caption, self.config)
        aug = text
        if self.config.get('eda_weight', 0) and re.search('[a-zA-Z]', text):
            from .eda import eda
            aug = eda(text, num_aug=1)[0].strip() or text
        return image, weak_image, text, weak_text, aug, self.ids[pid]


class re_test_dataset(RetrievalDataset):
    def __init__(self, config, transform):
        super().__init__(config, transform)
        self.image, self.text, self.g_pids, self.q_pids = [], [], [], []
        gallery, ids = {}, {}
        for path, pid, text in annotations([config['test_file']]):
            label = ids.setdefault(pid, len(ids))
            if path not in gallery:
                gallery[path] = label
                self.image.append(path)
                self.g_pids.append(label)
            elif gallery[path] != label:
                raise ValueError(f'Inconsistent identity for {path}')
            self.text.append(pre_caption(text, config))
            self.q_pids.append(label)

    def __len__(self):
        return len(self.image)

    def __getitem__(self, index):
        return self.load(self.image[index]), index
