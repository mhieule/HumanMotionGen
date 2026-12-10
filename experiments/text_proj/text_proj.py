"""Learned text projection instead of PCA (E005c; spec docs/superpowers/specs/2026-12-10-e005c-learned-text-projection-design.md).

Installed by experiments/text_encoder/text_store.install() (after --text_store and --text_tokens), so every
entry script that supports E005/E005b also gets one more model option:

    --text_proj learned   default '' = off (E005 / E005b unchanged, byte for byte)

On (requires E005b's setup, but with the RAW stores: --text_store .../qwen3-emb-4b/raw and
--text_tokens .../qwen3-emb-4b/tokens/raw):
  * pooled vector: raw 2560-D -> L2 -> proj_text  = Linear(2560, 512, bias=False) -> MDM's unchanged embed_text
  * word tokens:   raw 2560-D -> L2 -> proj_tokens = Linear(2560, 512, bias=False) -> E005b's embed_text_tokens
  * both projections start as exactly E005b's fixed map: weight = scale * W_pca^T (transform.npz of the
    PCA-512 stores), so at step 0 the model computes what E005b computed (up to E005b's float16 storage
    rounding of the token features). From then on they are trained like every other weight.
  * no bias: the PCA projection had none, and with no bias CFG's dropped text (zero vector) stays zero.
  * created after E005b's layers with the global RNG state saved and restored (the init copies the PCA
    matrices, so no random number is used anyway): every shared weight and every random stream is E005b's.
"""
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STORES = Path(__file__).resolve().parents[2] / 'mdm_assets/text_store/qwen3-emb-4b'
PCA = {'text': STORES / 'pca512/transform.npz', 'tokens': STORES / 'tokens/pca512/transform.npz'}
_installed = False


def pca_linear(path):
    """Linear(2560, 512, bias=False) equal to x -> scale * x @ W (the PCA-512 store transform, uncentred)."""
    t = np.load(path)
    W, scale = t['W'], float(t['scale'])
    lin = nn.Linear(W.shape[0], W.shape[1], bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(scale * W.T).float())
    return lin


def _encode_text(self, raw_text):
    """Pooled vector: raw store lookup -> L2 -> learned projection. Shape [1, B, 512], as E005's lookup."""
    from text_store import get_store
    raw = get_store(self.text_store).lookup(list(raw_text), self.proj_text.weight.device)
    return self.proj_text(F.normalize(raw, dim=-1)).unsqueeze(0)


def project_tokens(self, tok):
    """Word tokens [T, B, 2560] (zeros at padding) -> L2 per token -> learned projection [T, B, 512]."""
    return self.proj_tokens(F.normalize(tok, dim=-1))   # padding stays exactly zero (no bias)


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
        group.add_argument('--text_proj', default='', choices=['', 'learned'],
                           help="E005c: 'learned' = trainable 2560->512 projections initialised from PCA, on raw stores")

    parser_util.add_model_options = add_model_options

    stock_get_model_args = model_util.get_model_args

    def get_model_args(args, data):
        out = stock_get_model_args(args, data)
        out['text_proj'] = getattr(args, 'text_proj', '') or ''
        return out

    model_util.get_model_args = get_model_args

    stock_init = MDM.__init__   # already wrapped by text_store and text_tokens; text_proj is passed through to them

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        if not kwargs.get('text_proj'):
            return
        assert getattr(self, 'text_store', '') and getattr(self, 'text_tokens', ''), \
            '--text_proj learned needs --text_store and --text_tokens (raw stores)'
        rng = torch.get_rng_state()
        self.proj_text = pca_linear(PCA['text'])
        self.proj_tokens = pca_linear(PCA['tokens'])
        torch.set_rng_state(rng)
        self.text_proj = kwargs['text_proj']
        self.encode_text = types.MethodType(_encode_text, self)

    MDM.__init__ = __init__
    _installed = True
