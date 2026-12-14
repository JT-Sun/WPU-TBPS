"""MALS attribute prompt learning, adapted from APTM (licenses/APTM.txt)."""
import random

import torch
import torch.nn.functional as F


def prompt_targets(label):
    # Prompt 2j describes value 0 and prompt 2j+1 describes value 1.
    # Both entries of an unknown attribute must be ignored.
    negative = torch.where(label == -1, -1, 1 - label)
    return torch.stack((negative, label), dim=2).flatten(1)


class AttributeLosses:
    def _attribute_ce(self, logits, target):
        # Preserve APTM's zero contribution for a completely unknown column.
        losses = F.cross_entropy(logits.float(), target, label_smoothing=self.attr_smoothing,
                                 ignore_index=-1, reduction='none')
        return losses.sum() / target.ne(-1).sum().clamp_min(1)

    def get_contrastive_loss_attr(self, image_feat, text_feat, label):
        image_feat = F.normalize(image_feat, dim=-1)
        text_feat = F.normalize(text_feat, dim=-1)
        scores = image_feat @ text_feat.T / self.temp.clamp_min(1e-6)
        return torch.stack([self._attribute_ce(scores[:, 2*j:2*j+2], label[:, j])
                            for j in range(label.size(1))]).mean()

    def get_matching_loss_attr(self, image_embeds, image_atts, text_embeds, text_atts, label):
        targets = prompt_targets(label)
        batch = len(image_embeds)
        values = []
        for j in random.sample(range(len(text_embeds)), 5):
            cross = self.get_cross_embeds(image_embeds, image_atts,
                                          text_embeds[j].expand(batch, -1, -1),
                                          text_atts[j].expand(batch, -1))
            values.append(self._attribute_ce(self.itm_head(cross[:, 0]), targets[:, j]))
        return torch.stack(values).mean()

    def get_mlm_loss_attr(self, text_ids_masked, text_atts, image_embeds, image_atts,
                          masked_pos, masked_ids, label):
        matches = prompt_targets(label).T.eq(1)
        active = matches.any(1)
        if not active.any():
            return image_embeds.float().sum() * 0
        rows = torch.multinomial(matches[active].float(), 1).flatten()
        return self.text_encoder(
            text_ids_masked[active], attention_mask=text_atts[active],
            encoder_hidden_states=image_embeds[rows], encoder_attention_mask=image_atts[rows],
            return_dict=True, labels=masked_ids[active], masked_pos=masked_pos[active]).loss

    def attribute_loss(self, x, att, fi, prompts, masked, label):
        text = self.get_text_embeds(*prompts)
        ft = self.text_proj(text[:, 0]).float()
        return (self.get_contrastive_loss_attr(fi, ft, label)
                + self.get_matching_loss_attr(x, att, text, prompts[1], label)
                + self.get_mlm_loss_attr(masked[0], prompts[1], x, att, masked[1], masked[2], label)) / 3
