"""Regression tests for the ijnew and MALS training paths."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml
from timm.models.swin_transformer_v2 import SwinTransformerV2

from dataset.attributes import ATTRIBUTE_PROMPTS
from dataset.re_dataset import re_train_dataset
from models.aptm import objective, pretrain_negatives, uncertainty
from models.attributes import prompt_targets
from models.model_retrieval import APTM_Retrieval, APTM_Retrieval_uncertainty_ijnew


def tiny_model(dataset):
    cfg = yaml.safe_load(Path(f'configs/Retrieval_{dataset}.yaml').read_text())
    bert = json.loads(Path(cfg['text_config']).read_text())
    bert.update(hidden_size=16, num_attention_heads=2, intermediate_size=32,
                num_hidden_layers=2, fusion_layer=1, vocab_size=32)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'bert.json'
        path.write_text(json.dumps(bert))
        cfg.update(text_config=str(path), embed_dim=12, image_res=64)
        vision = SwinTransformerV2(img_size=64, window_size=2, num_classes=0,
                                   embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 2, 4, 8))
        cls = APTM_Retrieval if dataset == 'gene' else APTM_Retrieval_uncertainty_ijnew
        with patch('models.aptm.timm.create_model', return_value=vision):
            return cls(cfg).eval()


def tokens(n):
    ids = torch.randint(1, 32, (n, 7))
    masked = ids.clone()
    masked[:, 1] = 0
    return (ids, torch.ones_like(ids)), (masked, torch.ones(n, 1, dtype=torch.long), ids[:, 1:2])


class IJNewTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(34)
        self.pid = torch.tensor([0, 0, 1, 2])

    def test_weak_sampling_and_label_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'train.json'
            row = dict(image='one', image_id=7, caption=['a', 'b'])
            path.write_text(json.dumps([row, dict(row, image='two', caption='c')]))
            cfg = dict(dataset='cuhk', train_file=[path], image_root=folder)
            for option, candidates in [('annotation', [1, 2]), ('view', [2])]:
                ds = re_train_dataset(dict(cfg, weak_sampling=option), None)
                with patch('dataset.re_dataset.random.choice', return_value=2) as draw:
                    ds.weak_index(0)
                    draw.assert_called_once_with(candidates)
            for label in ([0] * 26, [2] * 27, None):
                path.write_text(json.dumps([dict(row, label=label)]))
                with self.assertRaisesRegex(ValueError, '27'):
                    re_train_dataset(dict(cfg, dataset='gene', attr=True), None)

    def test_mals_sampler_probabilities_and_identity(self):
        fi, ft, temp = torch.randn(4, 6), torch.randn(4, 6), torch.tensor(0.4)
        sim = F.normalize(fi) @ F.normalize(ft).T / temp
        same = self.pid[:, None] == self.pid[None, :]
        with patch('torch.multinomial', wraps=torch.multinomial) as draw:
            i, t = pretrain_negatives(fi, ft, self.pid, temp)
            self.assertEqual(draw.call_count, 2)
            for call, scores in zip(draw.call_args_list, [sim.T, sim]):
                expected = (scores.softmax(1) + 1e-5).masked_fill(same, 0)
                torch.testing.assert_close(call.args[0], expected)
        self.assertTrue((self.pid[i[:, 0]] == self.pid[t[:, 0]]).all())
        self.assertTrue((self.pid[i[:, 1:]] != self.pid[t[:, 1:]]).all())
        with self.assertRaises(ValueError):
            pretrain_negatives(fi, ft, torch.zeros_like(self.pid), temp)

    def test_ijnew_banks_counts_and_weights(self):
        model = tiny_model('cuhk')
        image = torch.randn(4, 3, 64, 64)
        text, masked = tokens(4)
        weak, _ = tokens(4)
        args = (image, image.flip(3), *text, *weak, *masked)
        for k in (1, 2):
            model.k = k
            with patch('torch.multinomial', side_effect=AssertionError('Expected Top-K')), \
                    patch.object(model, 'matching_loss', wraps=model.matching_loss) as match:
                parts = model(*args, idx=self.pid, return_parts=True)
            self.assertEqual(match.call_count, 3)
            strong, txt, img = [c.args[3] for c in match.call_args_list]
            n = len(self.pid)
            anchor = torch.arange(n)
            torch.testing.assert_close(txt[1][:, 0], anchor + n)
            torch.testing.assert_close(img[0][:, 0], anchor + n)
            torch.testing.assert_close(txt[1][:, 1], strong[1][:, 1])
            torch.testing.assert_close(img[0][:, 1], strong[0][:, 2])
            self.assertEqual(sum(i.size(1) - 1 for i, _ in (strong, txt, img)), 2 + 2*k)
            for i, t in (strong, txt, img):
                self.assertTrue((self.pid[i[:, 1:]] != self.pid[t[:, 1:]]).all())
            torch.manual_seed(3)
            u, itc, itm, mlm, acc = model(*args, idx=self.pid)
            self.assertTrue(0 <= acc <= 1)
            for alpha in (0.1, 0.5):
                torch.testing.assert_close(objective(parts, alpha, 0.1), itc + itm + mlm + alpha * u)
        objective(parts, 0.5, 0.1).backward()
        self.assertNotEqual(model.log_gamma.grad.item(), 0)

    def test_wora_top50_config(self):
        cfg = yaml.safe_load(Path('configs/Retrieval_gene_wora_top50.yaml').read_text())
        base = yaml.safe_load(Path('configs/Retrieval_gene.yaml').read_text())
        names = ['4x']
        for family in ('c_g_a', 'i_g_a'):
            names.extend([family] + [f'{family}_{i}' for i in range(44)])
        files = [f'data/finetune/gene_attrs/g_{name}_attrs.json' for name in names]
        self.assertEqual(cfg, dict(base, train_file=files, image_root='images/CUHK-PEDES/'))

    def test_uncertainty_reductions(self):
        model = tiny_model('cuhk')
        feats = [torch.randn(4, 6, requires_grad=True) for _ in range(4)]
        u = uncertainty(*feats)
        values = torch.arange(1., 5.)
        for mode, weights in [('batch', u.mean()), ('pair', u)]:
            model.u_reduction = mode
            loss = model.get_uncentrainty_loss_itc(values, *feats)
            torch.testing.assert_close(loss, (values / weights + weights).mean())
            loss.backward()
            self.assertTrue(all(f.grad is None for f in feats))

    def test_mals_prompts_and_gradients(self):
        self.assertEqual(len(ATTRIBUTE_PROMPTS), 54)
        self.assertEqual(prompt_targets(torch.tensor([[0, 1, -1]])).tolist(), [[1, 0, 0, 1, -1, -1]])
        model = tiny_model('gene')
        image = torch.randn(4, 3, 64, 64)
        text, masked = tokens(4)
        prompts, masks = tokens(54)
        label = torch.full((4, 27), -1)
        args = (image, text, self.pid, masked)
        opts = dict(prompts=prompts, prompt_masks=masks, label=label)
        self.assertEqual(model(*args, **opts)['attr'].item(), 0)
        label[0, :] = 0
        label[1, :] = 1
        with patch.object(model.text_encoder, 'forward', wraps=model.text_encoder.forward) as enc:
            parts = model(*args, **opts)
        image_tokens, _ = model.get_vision_embeds(image)
        selected = enc.call_args.kwargs['encoder_hidden_states']
        torch.testing.assert_close(selected, image_tokens[[0, 1] * 27])
        parts['attr'].backward()
        for layer in (model.itm_head[-1], model.vision_proj, model.text_proj):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
