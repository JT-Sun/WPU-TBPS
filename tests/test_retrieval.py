"""Offline forward and backward pass through reduced SwinV2 and BERT encoders."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from timm.models.swin_transformer_v2 import SwinTransformerV2

from models.aptm import objective
from models.model_retrieval import APTM_Retrieval
from Retrieval import load_checkpoint


class RetrievalTest(unittest.TestCase):
    def test_update_and_reload(self):
        torch.manual_seed(12)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = yaml.safe_load(Path('configs/Retrieval_cuhk.yaml').read_text())
            bert = json.loads(Path(cfg['text_config']).read_text())
            bert.update(hidden_size=16, num_attention_heads=2, intermediate_size=32,
                        num_hidden_layers=2, fusion_layer=1, vocab_size=32)
            config_path = Path(tmp) / 'bert.json'
            config_path.write_text(json.dumps(bert))
            cfg.update(text_config=str(config_path), embed_dim=12, image_res=64)
            vision = SwinTransformerV2(img_size=64, window_size=2, num_classes=0,
                                        embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 2, 4, 8))
            with patch('models.aptm.timm.create_model', return_value=vision):
                model = APTM_Retrieval(cfg)

            image = torch.randn(4, 3, 64, 64)
            ids = torch.randint(1, 32, (4, 7))
            text = (ids, torch.ones_like(ids))
            masked = (ids.clone(), torch.ones(4, 1, dtype=torch.long), ids[:, 1:2])
            masked[0][:, 1] = 0
            pid = torch.arange(4)
            base = model(image, text, pid, masked)
            self.assertEqual(set(base), {'mlm', 'itc', 'itm'})
            losses = model(image, text, pid, masked, image.flip(3), (ids.flip(1), text[1]), text)
            total = objective(losses, cfg['alpha'], cfg['beta'])
            total.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            torch.optim.SGD(model.parameters(), lr=0.001).step()
            gamma = model.log_gamma.item()
            self.assertNotEqual(gamma, 0.0)
            file = Path(tmp) / 'weights.pth'
            torch.save({'model': model.state_dict()}, file)
            with torch.no_grad():
                model.log_gamma.zero_()
            load_checkpoint(model, file, evaluate=True)
            self.assertEqual(gamma, model.log_gamma.item())
