import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import ToTensor

from dataset.re_dataset import re_train_dataset, re_test_dataset
from models.aptm import contrastive, matching_groups, objective, uitc, uncertainty
from reTools import mAP, minmax


class WeakPairTests(unittest.TestCase):
    def test_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for i, pid in enumerate([10, 10, 70]):
                path = f'{i}.png'
                Image.new('RGB', (3, 3), (i * 100, 0, 0)).save(root / path)
                captions = ['one', 'another'] if i == 0 else [str(i)]
                rows.append(dict(image=path, image_id=pid, caption=captions))
            source = root / 'test.json'
            source.write_text(json.dumps(rows))
            cfg = dict(image_root=root, train_file=[source], test_file=source, max_words=6, dataset='cuhk')
            train = re_train_dataset(cfg, ToTensor())
            self.assertEqual(train[0][3], '1')
            self.assertAlmostEqual(train[0][1][0, 0, 0].item(), 100 / 255)
            self.assertEqual(train.weak_index(3), 3)
            gallery = re_test_dataset(cfg, ToTensor())
            self.assertEqual(gallery.g_pids, [0, 0, 1])
            self.assertEqual(gallery.q_pids, [0, 0, 0, 1])

    def test_equations_3_and_4(self):
        x = torch.eye(3, requires_grad=True)
        y = torch.diag(torch.tensor([1., -1., 1.]))
        u = uncertainty(x, x, y, -torch.eye(3))
        torch.testing.assert_close(u, torch.tensor([1., math.e, 1.]))
        self.assertFalse(u.requires_grad)
        loss = torch.tensor([2., 3., 4.], requires_grad=True)
        log_gamma = torch.tensor(0., requires_grad=True)
        result = uitc(loss, u, log_gamma)
        torch.testing.assert_close(result, (loss / u + u).mean())
        result.backward()
        torch.testing.assert_close(loss.grad, 1 / (3 * u))
        torch.testing.assert_close(log_gamma.grad, (u - loss / u).mean())

    def test_itc(self):
        emb = torch.eye(3)
        ids = torch.tensor([1, 2, 1])
        logp = F.log_softmax(emb, dim=1)
        expected = torch.stack([-(logp[0, 0] + logp[0, 2]) / 2, -logp[1, 1],
                                -(logp[2, 0] + logp[2, 2]) / 2])
        torch.testing.assert_close(contrastive(emb, emb, ids, torch.tensor(1.)), expected)

    def test_gitm_groups(self):
        torch.manual_seed(8)
        x, y = (F.normalize(torch.rand(5, 7), dim=1) for _ in range(2))
        ids = torch.tensor([1, 1, 2, 3, 4])
        bank = ids.repeat(2)
        for k in [1, 2]:
            strong, txt, img = matching_groups(x, y, ids, k)
            self.assertEqual(sum(a.shape[1] for a, _ in (strong, txt, img)), 5 + 2 * k)
            for i, t in (strong, txt, img):
                self.assertTrue((bank[i[:, 0]] == bank[t[:, 0]]).all())
                self.assertTrue((bank[i[:, 1:]] != bank[t[:, 1:]]).all())
            for q in range(len(ids)):
                pool = [j for j in range(len(ids)) if ids[q] != ids[j]]
                ti = sorted(pool, key=lambda j: float(x[q] @ y[j]), reverse=True)
                ii = sorted(pool, key=lambda j: float(x[j] @ y[q]), reverse=True)
                self.assertEqual(txt[1][q].tolist(), [q + 5] + ti[:k])
                self.assertEqual(img[0][q].tolist(), [q + 5] + ii[:k])
        with self.assertRaises(ValueError):
            matching_groups(x, y, torch.ones(5), 2)

    def test_total(self):
        parts = dict(mlm=1., itc=2., itm=3., uitc=4., gitm_txt=5., gitm_img=6.)
        for task in ('cuhk', 'icfg', 'rstp'):
            cfg = yaml.safe_load(Path(f'configs/Retrieval_{task}.yaml').read_text())
            self.assertAlmostEqual(objective(parts, cfg['alpha'], cfg['beta']), 9.1)
            self.assertEqual(cfg['gitm_k'], 2)

    def test_full_gallery(self):
        scores = torch.tensor([[3., 2., 1.], [2., 1., 3.]])
        result = mAP(scores, [1, 2, 1], [1, 2])
        self.assertAlmostEqual(result['R@1'], 50)
        self.assertAlmostEqual(result['mAP'], 100 * ((1 + 2 / 3) / 2 + 1 / 3) / 2, places=4)
        self.assertEqual(minmax(torch.ones(2)).sum(), 0)


if __name__ == '__main__':
    unittest.main()
