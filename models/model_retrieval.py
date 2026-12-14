"""Training paths for paired pretraining and weak-pair fine-tuning."""
import torch
from torch import nn

from .aptm import APTM, contrastive, matching_groups, uncertainty, uitc


class APTM_Retrieval(APTM):
    def __init__(self, config, pretrained=False):
        super().__init__(config, pretrained)
        self.k = config.get('gitm_k', 2)
        self.smoothing = config.get('label_smoothing', 0.0)
        self.eda_weight = config.get('eda_weight', 0.0)
        self.log_gamma = nn.Parameter(torch.zeros(()), requires_grad=config['dataset'] != 'gene')

    def forward(self, image, text, idx, masked, weak_image=None, weak_text=None, eda=None):
        x, x_atts = self.get_vision_embeds(image)
        y = self.get_text_embeds(*text)
        fi, ft = self.get_features(x, y)
        strong, txt, img = matching_groups(fi, ft, idx, self.k if weak_image is not None else 1)
        loss = {
            'itc': contrastive(fi, ft, idx, self.temp).mean(),
            'itm': self.matching_loss(x, y, text[1], strong, self.smoothing),
            'mlm': self.text_encoder(
                masked[0], attention_mask=text[1], encoder_hidden_states=x,
                encoder_attention_mask=x_atts, masked_pos=masked[1],
                labels=masked[2], return_dict=True).loss,
        }
        if eda is not None:
            aug = self.get_text_embeds(*eda)
            fa = nn.functional.normalize(self.text_proj(aug[:, 0]).float(), dim=-1)
            aug_group = matching_groups(fi, fa, idx, 1)[0]
            loss['itc'] += self.eda_weight * contrastive(fi, fa, idx, self.temp).mean()
            loss['itm'] += self.eda_weight * self.matching_loss(
                x, aug, eda[1], aug_group, self.smoothing)

        if weak_image is None:
            return loss

        xw, _ = self.get_vision_embeds(weak_image)
        yw = self.get_text_embeds(*weak_text)
        fiw, ftw = self.get_features(xw, yw)
        u = uncertainty(fi, ft, fiw, ftw)
        loss['uitc'] = uitc(contrastive(fi, ftw, idx, self.temp), u, self.log_gamma)
        loss['gitm_txt'] = self.matching_loss(
            x, torch.cat([y, yw]), torch.cat([text[1], weak_text[1]]), txt, self.smoothing)
        loss['gitm_img'] = self.matching_loss(
            torch.cat([x, xw]), y, text[1], img, self.smoothing)
        return loss
