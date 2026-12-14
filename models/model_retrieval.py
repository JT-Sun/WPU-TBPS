"""APTM attribute pretraining and WPU weak-pair retrieval."""
import torch
from torch import nn

from .aptm import APTM, matching_groups


class APTM_Retrieval(APTM):
    def __init__(self, config, pretrained=False):
        super().__init__(config, pretrained)
        self.k = config.get('gitm_k', 2)
        self.mining = config.get('mining', 'ijnew')
        self.u_reduction = config.get('u_reduction', 'pair')
        if self.k not in (1, 2) or self.mining not in ('ijnew', 'topk'):
            raise ValueError('Use gitm_k=1 or 2 and mining=ijnew or topk')
        if self.u_reduction not in ('batch', 'pair'):
            raise ValueError('Use u_reduction=batch or pair')
        self.smoothing = config.get('label_smoothing', 0.0)
        self.eda_weight = config.get('eda_weight', 0.0)
        self.attr = config.get('attr', False)
        self.log_gamma = nn.Parameter(torch.zeros(()), requires_grad=config['dataset'] != 'gene')

    def forward(self, image, text, idx, masked, weak_image=None, weak_text=None, eda=None,
                prompts=None, prompt_masks=None, label=None, return_accuracy=False):
        x, x_atts = self.get_vision_embeds(image)
        y = self.get_text_embeds(*text)
        fi, ft = self.get_features(x, y)
        if self.mining == 'topk' and weak_image is not None:
            strong, txt, img = matching_groups(fi, ft, idx, self.k)
            itm, acc = self.matching_loss(x, y, text[1], strong, self.smoothing, with_acc=True)
        else:
            itm, acc = self.get_matching_loss_acc(x, x_atts, fi, y, text[1], ft, idx)
        loss = {
            'itc': self.get_contrastive_loss(fi, ft, idx),
            'itm': itm,
            'mlm': self.text_encoder(
                masked[0], attention_mask=text[1], encoder_hidden_states=x,
                encoder_attention_mask=x_atts, masked_pos=masked[1],
                labels=masked[2], return_dict=True).loss,
        }
        if self.attr:
            if label is None or prompts is None or prompt_masks is None:
                raise ValueError('MALS attribute training requires prompts, masks and labels')
            loss['attr'] = self.attribute_loss(x, x_atts, fi, prompts, prompt_masks, label)
        if eda is not None:
            aug = self.get_text_embeds(*eda)
            fa = nn.functional.normalize(self.text_proj(aug[:, 0]).float(), dim=-1)
            if self.mining == 'ijnew':
                aug_loss, _ = self.get_matching_loss_acc(x, x_atts, fi, aug, eda[1], fa, idx)
            else:
                group = matching_groups(fi, fa, idx, 1)[0]
                aug_loss = self.matching_loss(x, aug, eda[1], group, self.smoothing)
            loss['itc'] += self.eda_weight * self.get_contrastive_loss(fi, fa, idx)
            loss['itm'] += self.eda_weight * aug_loss

        if weak_image is not None:
            xw, xw_atts = self.get_vision_embeds(weak_image)
            yw = self.get_text_embeds(*weak_text)
            fiw, ftw = self.get_features(xw, yw)
            weak_itc = self.get_contrastive_loss(fi, ftw, idx, reduction='none')
            loss['uitc'] = self.get_uncentrainty_loss_itc(weak_itc, fi, ft, fiw, ftw)
            if self.mining == 'ijnew':
                text_branch = (self.get_matching_loss_acc_ijtext_c2 if self.k == 2
                               else self.get_matching_loss_acc_ijtext_c)
                image_branch = (self.get_matching_loss_acc_ijimg_c2 if self.k == 2
                                else self.get_matching_loss_acc_ijimg_c)
                loss['gitm_txt'], _ = text_branch(x, x_atts, fi, yw, weak_text[1], ftw, idx)
                loss['gitm_img'], _ = image_branch(xw, xw_atts, fiw, y, text[1], ft, idx)
            else:
                loss['gitm_txt'] = self.matching_loss(
                    x, torch.cat([y, yw]), torch.cat([text[1], weak_text[1]]), txt, self.smoothing)
                loss['gitm_img'] = self.matching_loss(
                    torch.cat([x, xw]), y, text[1], img, self.smoothing)
        return (loss, acc) if return_accuracy else loss


class APTM_Retrieval_uncertainty_ijnew(APTM_Retrieval):
    """Weak-pair entry point with the original positional arguments and tuple output."""

    def __init__(self, config, tokenizer=None, pretrained=False):
        super().__init__(config, pretrained)
        self.tokenizer = tokenizer
        self.beta = config.get('beta', 0.1)

    def forward(self, image, weak_neg_image, text_ids, text_atts, text_weak_neg_ids,
                text_weak_neg_atts, text_ids_masked=None, masked_pos=None, masked_ids=None,
                idx=None, attr_text_ids=None, attr_text_atts=None, attr_text_ids_masked=None,
                attr_masked_pos=None, attr_masked_ids=None, label=None, text_ids_eda=None,
                text_atts_eda=None, epoch=None, return_parts=False):
        if idx is None:
            raise ValueError('Pass person identities in idx')
        parts, acc = super().forward(
            image, (text_ids, text_atts), idx, (text_ids_masked, masked_pos, masked_ids),
            weak_image=weak_neg_image, weak_text=(text_weak_neg_ids, text_weak_neg_atts),
            eda=(text_ids_eda, text_atts_eda) if text_ids_eda is not None else None,
            prompts=(attr_text_ids, attr_text_atts) if label is not None else None,
            prompt_masks=(attr_text_ids_masked, attr_masked_pos, attr_masked_ids) if label is not None else None,
            label=label, return_accuracy=True)
        if return_parts:
            return parts
        if self.attr:
            return parts['itc'], parts['itm'], parts['mlm'], parts['attr'], acc
        itm = parts['itm'] + self.beta * (parts['gitm_txt'] + parts['gitm_img'])
        return parts['uitc'], parts['itc'], itm, parts['mlm'], acc
