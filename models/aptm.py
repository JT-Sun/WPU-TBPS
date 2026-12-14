"""Weak-pair objectives and in-batch group construction."""
import timm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.nn.functional import all_gather

from .attributes import AttributeLosses
from .bert import BertConfig, BertForMaskedLM


def gather(x):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return x
    return torch.cat(all_gather(x.contiguous()), dim=0)


def contrastive(image, text, pid, temperature):
    """Bidirectional ITC per anchor, with APTM's same-identity targets."""
    with torch.autocast(image.device.type, enabled=False):
        image, text = gather(image.float()), gather(text.float())
        pid = (torch.arange(len(image), device=image.device) if pid is None
               else gather(pid.reshape(-1)))
        targets = pid[:, None].eq(pid[None, :]).float()
        targets = targets / targets.sum(1, keepdim=True)
        scores = image @ text.T / temperature.clamp_min(1e-6)
        i2t = -(targets * scores.log_softmax(1)).sum(1)
        t2i = -(targets * scores.T.log_softmax(1)).sum(1)
        return (i2t + t2i) / 2


@torch.no_grad()
def uncertainty(image, text, weak_image, weak_text):
    """Eq. (3). The reliability path carries no gradients."""
    visual = F.cosine_similarity(image.float(), weak_image.float())
    verbal = F.cosine_similarity(text.float(), weak_text.float())
    return torch.exp(-0.5 * (visual + verbal))


def uitc(losses, u, log_gamma):
    """Eq. (4). Align the local uncertainty with globally gathered ITC rows."""
    scale = log_gamma.exp() * gather(u.detach())
    return (losses / scale.clamp_min(1e-6) + scale).mean()


@torch.no_grad()
def hard_negatives(image, text, pid, k):
    """Return top-k text and image indices for every local anchor."""
    with torch.autocast(image.device.type, enabled=False):
        sim = image.float() @ text.float().T
    same = pid[:, None].eq(pid[None, :])
    if k < 1 or (same.logical_not().sum(1) < k).any():
        raise ValueError(f"Each anchor needs at least {k} other-ID samples per device")
    sim.masked_fill_(same, -torch.inf)
    return sim.topk(k, dim=1).indices, sim.T.topk(k, dim=1).indices


def matching_groups(image, text, pid, k):
    """Index into [anchor; weak] token banks. Each row starts with a match."""
    neg_t, neg_i = hard_negatives(image, text, pid, k)
    a = torch.arange(len(pid), device=pid.device)[:, None]
    w = a + len(pid)
    strong = (torch.cat([a, a, neg_i[:, :1]], 1), torch.cat([a, neg_t[:, :1], a], 1))
    txt = (a.expand(-1, k + 1), torch.cat([w, neg_t], 1))
    img = (torch.cat([w, neg_i], 1), a.expand(-1, k + 1))
    return strong, txt, img


@torch.no_grad()
def sample_negatives(image, text, pid, temperature, direction='both'):
    """APTM multinomial sampling, recomputed for each pair of feature banks."""
    with torch.autocast(image.device.type, enabled=False):
        scores = F.normalize(image.float()) @ F.normalize(text.float()).T
        scores = scores / temperature.clamp_min(1e-6)
    same = pid[:, None].eq(pid[None, :])
    if same.all(1).any():
        raise ValueError('Each local batch needs at least two identities')

    def draw(logits):
        weights = (logits.softmax(1) + 1e-5).masked_fill(same, 0)
        return torch.multinomial(weights, 1).flatten()

    anchor = torch.arange(len(pid), device=pid.device)
    images, texts = [anchor], [anchor]
    if direction in ('both', 'image'):
        images.append(draw(scores.T))
        texts.append(anchor)
    if direction in ('both', 'text'):
        images.append(anchor)
        texts.append(draw(scores))
    return torch.stack(images, 1), torch.stack(texts, 1)


def objective(loss, alpha, beta):
    return (loss['mlm'] + loss['itc'] + loss['itm'] + alpha * loss['uitc']
            + beta * (loss['gitm_txt'] + loss['gitm_img']))


class APTM(AttributeLosses, nn.Module):
    """APTM encoders and shared matching head, with a SwinV2 token grid."""

    def __init__(self, config, pretrained=False):
        super().__init__()
        self.attr_smoothing = config.get("LabelSmooth", 0.0)
        self.vision_encoder = timm.create_model(
            config['vision_encoder'], pretrained=pretrained, num_classes=0,
            img_size=config['image_res'], drop_path_rate=config['drop_path_rate'])
        width = self.vision_encoder.num_features
        bert = BertConfig.from_json_file(config['text_config'])
        bert.encoder_width = width
        if pretrained:
            self.text_encoder = BertForMaskedLM.from_pretrained(config['text_encoder'], config=bert)
        else:
            self.text_encoder = BertForMaskedLM(bert)
        dim = bert.hidden_size
        self.vision_proj = nn.Linear(width, config['embed_dim'])
        self.text_proj = nn.Linear(dim, config['embed_dim'])
        self.temp = nn.Parameter(torch.tensor(config['temp']))
        self.itm_head = nn.Sequential(nn.Linear(dim, 2 * dim), nn.LayerNorm(2 * dim),
                                      nn.GELU(), nn.Linear(2 * dim, 2))

    def get_vision_embeds(self, image):
        grid = self.vision_encoder.forward_features(image).flatten(1, 2)
        tokens = torch.cat([grid.mean(1, keepdim=True), grid], dim=1)
        return tokens, tokens.new_ones(tokens.shape[:2], dtype=torch.long)

    def get_text_embeds(self, ids, atts):
        return self.text_encoder.bert(ids, attention_mask=atts, mode='text',
                                      return_dict=True).last_hidden_state

    def get_cross_embeds(self, image_embeds, image_atts, text_embeds, text_atts):
        return self.text_encoder.bert(
            encoder_embeds=text_embeds, attention_mask=text_atts,
            encoder_hidden_states=image_embeds, encoder_attention_mask=image_atts,
            return_dict=True, mode='fusion').last_hidden_state

    def get_features(self, image_embeds, text_embeds):
        image = F.normalize(self.vision_proj(image_embeds[:, 0]).float(), dim=-1)
        text = F.normalize(self.text_proj(text_embeds[:, 0]).float(), dim=-1)
        return image, text

    def get_contrastive_loss(self, image_feat, text_feat, idx=None, reduction='mean'):
        """APTM targets with a per-anchor option for uncertainty weighting."""
        values = contrastive(F.normalize(image_feat.float()), F.normalize(text_feat.float()),
                             idx, self.temp)
        if reduction == 'none':
            return values
        if reduction == 'mean':
            return values.mean()
        raise ValueError(f'Unknown reduction: {reduction}')

    def matching_loss(self, images, texts, masks, group, smoothing=0.0, image_atts=None, with_acc=False):
        i, t = group
        x = images[i.flatten()]
        att = x.new_ones(x.shape[:2], dtype=torch.long) if image_atts is None else image_atts[i.flatten()]
        fused = self.get_cross_embeds(x, att, texts[t.flatten()], masks[t.flatten()])
        logits = self.itm_head(fused[:, 0])
        labels = torch.zeros_like(i)
        labels[:, 0] = 1
        loss = F.cross_entropy(logits, labels.flatten(), label_smoothing=smoothing)
        if with_acc:
            return loss, logits.detach().argmax(1).eq(labels.flatten()).float().mean()
        return loss

    def get_matching_loss_acc(self, image_embeds, image_atts, image_feat,
                              text_embeds, text_atts, text_feat, idx=None, direction='both'):
        if idx is None:
            idx = torch.arange(len(image_feat), device=image_feat.device)
        group = sample_negatives(image_feat, text_feat, idx.flatten(), self.temp, direction)
        return self.matching_loss(image_embeds, text_embeds, text_atts, group,
                                  self.smoothing, image_atts, with_acc=True)

    def get_matching_loss_acc_ijtext_c2(self, image_embeds, image_atts, image_feat,
                                        text_embeds, text_atts, text_feat, idx=None):
        """Strong images and weak texts. Draw a negative in both directions."""
        return self.get_matching_loss_acc(image_embeds, image_atts, image_feat,
                                          text_embeds, text_atts, text_feat, idx)

    def get_matching_loss_acc_ijimg_c2(self, image_embeds, image_atts, image_feat,
                                       text_embeds, text_atts, text_feat, idx=None):
        """Weak images and strong texts. Draw a negative in both directions."""
        return self.get_matching_loss_acc(image_embeds, image_atts, image_feat,
                                          text_embeds, text_atts, text_feat, idx)

    def get_matching_loss_acc_ijtext_c(self, *args, **kwargs):
        return self.get_matching_loss_acc(*args, direction='image', **kwargs)

    def get_matching_loss_acc_ijimg_c(self, *args, **kwargs):
        return self.get_matching_loss_acc(*args, direction='text', **kwargs)

    def get_uncentrainty_loss_itc(self, loss_itc_ij, image_feat_i, text_feat_i,
                                  image_feat_j, text_feat_j):
        """Historical method name. Eq. (3) is detached in both reductions."""
        u = uncertainty(image_feat_i, text_feat_i, image_feat_j, text_feat_j)
        if self.u_reduction == 'batch':
            scale = self.log_gamma.exp() * gather(u).mean()
            return loss_itc_ij.mean() / scale.clamp_min(1e-6) + scale
        return uitc(loss_itc_ij, u, self.log_gamma)
