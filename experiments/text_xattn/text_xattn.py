"""Word tokens through cross-attention instead of the encoder sequence (E005d;
spec docs/superpowers/specs/2026-12-13-e005d-text-cross-attention-design.md).

Installed by experiments/text_encoder/text_store.install() (after --text_store, --text_tokens, --text_proj), so
every entry script that supports E005/E005b also gets one more model option:

    --text_xattn   default off (E005 / E005b / E005c unchanged, byte for byte)

On (requires E005b's setup: --text_store .../pca512 --text_tokens .../tokens/pca512, no --text_proj):
  * the encoder sequence goes back to stock MDM's [cond, frame_1..frame_F] with E005's sinusoidal positions;
    cond is unchanged (timestep embedding + E005's pooled text vector).
  * the word tokens are built exactly as in E005b (stored PCA-512 -> embed_text_tokens + text_pos + text_type,
    same layers, same starting weights) but become the keys/values of a cross-attention block that is inserted
    into each of the 8 layers between self-attention and the feed-forward block:
        h = norm1(h + SelfAttn(h))          (stock layer, unchanged weights)
        h = normX(h + CrossAttn(h, text))   (new: 4 heads, dropout 0.1, post-norm, as nn.TransformerDecoderLayer)
        h = norm2(h + FFN(h))               (stock layer, unchanged weights)
    This is the block order of LingBot-World / Wan (self-attention -> text cross-attention -> FFN).
    The text tokens are context only: they are not updated from layer to layer and frames do not write to them.
  * padding of shorter captions is masked as keys. CFG: samples whose pooled vector mask_cond drops get every
    text key masked and their cross-attention output multiplied by 0 (one key is left unmasked only to avoid a
    softmax over nothing), so the unconditional model never sees the caption. No extra random number is drawn.
  * the new blocks are created after E005b's layers, from their own fixed seed with the global RNG state saved
    and restored, so every E005b weight and every later random stream (data order) is E005b's.
"""
import torch
import torch.nn as nn

NEW_LAYER_SEED = 5006
_installed = False


class CrossAttnBlock(nn.Module):
    """The middle block of nn.TransformerDecoderLayer (post-norm): x -> norm(x + dropout(attn(x, mem)) * keep)."""

    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mem, mem_pad, keep):
        a = self.attn(x, mem, mem, key_padding_mask=mem_pad, need_weights=False)[0]
        return self.norm(x + self.dropout(a) * keep)


def _forward(self, x, timesteps, y=None):
    """MDM.forward for trans_enc + text, word tokens through cross-attention (see module docstring)."""
    from text_tokens import get_store
    bs, njoints, nfeats, nframes = x.shape
    time_emb = self.embed_timestep(timesteps)                                     # [1, bs, d]
    force_mask = y.get('uncond', False)
    enc_text = y['text_embed'] if 'text_embed' in y.keys() else self.encode_text(y['text'])
    masked = self.mask_cond(enc_text, force_mask=force_mask)                     # stock coin, stock RNG use
    dropped = masked[0].abs().sum(-1) == 0                                        # [bs] text dropped (CFG)
    emb = self.embed_text(masked) + time_emb                                      # emb_policy 'add', as stock

    x = self.input_process(x)                                                     # [F, bs, d]
    h = self.sequence_pos_encoder(torch.cat((emb, x), axis=0))                   # stock MDM sequence

    tok, pad = get_store(self.text_tokens).lookup(list(y['text']), x.device)    # [T, bs, 512], [bs, T]
    T = tok.shape[0]
    mem = self.embed_text_tokens(tok) + self.text_pos[:T, None] + self.text_type # [T, bs, d], E005b's tokens
    pad = pad | dropped[:, None]
    pad[:, 0] &= ~dropped                     # dropped rows: one key left open (zero output below), no NaN
    keep = (~dropped).to(h.dtype)[None, :, None]                                  # [1, bs, 1]

    frames_mask = torch.zeros(bs, nframes, dtype=torch.bool, device=x.device)
    if self.mask_frames and y['mask'].shape[-1] > 1:
        frames_mask = torch.logical_not(y['mask'][..., :nframes].squeeze(1).squeeze(1)).to(device=x.device)
    key_mask = torch.cat((torch.zeros(bs, 1, dtype=torch.bool, device=x.device), frames_mask), dim=1)

    for layer, xa in zip(self.seqTransEncoder.layers, self.text_xattn_blocks):  # post-norm, as stock
        h = layer.norm1(h + layer._sa_block(h, None, key_mask, is_causal=False))
        h = xa(h, mem, pad, keep)
        h = layer.norm2(h + layer._ff_block(h))
    return self.output_process(h[1:])                                             # frames only


def encoder_loop(self, h, key_mask):
    """The layer loop above without the cross-attention blocks (test X0: equals nn.TransformerEncoder)."""
    for layer in self.seqTransEncoder.layers:
        h = layer.norm1(h + layer._sa_block(h, None, key_mask, is_causal=False))
        h = layer.norm2(h + layer._ff_block(h))
    return h


def install():
    """Called by text_store.install(); idempotent."""
    global _installed
    if _installed:
        return
    import utils.parser_util as parser_util
    import utils.model_util as model_util
    from model.mdm import MDM

    stock_add_model_options = parser_util.add_model_options

    def add_model_options(parser):
        stock_add_model_options(parser)
        group = next(g for g in parser._action_groups if g.title == 'model')
        group.add_argument('--text_xattn', action='store_true',
                           help='E005d: word tokens (--text_tokens) through cross-attention in every layer '
                                'instead of inside the encoder sequence')

    parser_util.add_model_options = add_model_options

    stock_get_model_args = model_util.get_model_args

    def get_model_args(args, data):
        out = stock_get_model_args(args, data)
        out['text_xattn'] = bool(getattr(args, 'text_xattn', False))
        return out

    model_util.get_model_args = get_model_args

    stock_init = MDM.__init__   # already wrapped by text_store, text_tokens and text_proj

    def __init__(self, *args, text_xattn=False, **kwargs):
        stock_init(self, *args, **kwargs)
        if not text_xattn:
            return
        assert getattr(self, 'text_tokens', ''), '--text_xattn needs --text_tokens (and --text_store)'
        assert not kwargs.get('text_proj'), 'E005d is E005b + cross-attention; not combined with --text_proj'
        assert self.arch == 'trans_enc' and self.seqTransEncoder.norm is None
        layer = self.seqTransEncoder.layers[0]
        assert not layer.norm_first
        rng = torch.get_rng_state()
        torch.manual_seed(NEW_LAYER_SEED)
        self.text_xattn_blocks = nn.ModuleList(
            CrossAttnBlock(self.latent_dim, self.num_heads, self.dropout) for _ in range(self.num_layers))
        torch.set_rng_state(rng)
        self.text_xattn = True

    MDM.__init__ = __init__

    stock_forward = MDM.forward   # text_tokens' wrapper (E005b sequence when text_tokens is set)

    def forward(self, x, timesteps, y=None):
        if getattr(self, 'text_xattn', False):
            return _forward(self, x, timesteps, y)
        return stock_forward(self, x, timesteps, y)

    MDM.forward = forward
    _installed = True
