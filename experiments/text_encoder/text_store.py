"""Precomputed text embeddings for MDM (E005; spec docs/superpowers/specs/2026-12-03-e005-qwen-text-encoder-design.md).

Call install() at the top of an entry script, before MDM parses arguments or builds a model:
    sys.path.insert(0, '<repo>/experiments/text_encoder'); from text_store import install; install()

It adds one model option, --text_store DIR (a store built by build_store.py; default '' = stock CLIP).
With the option set, MDM's constructor runs unchanged (CLIP included, so every weight and every
random stream is exactly the stock one), then CLIP is deleted and encode_text becomes a lookup
caption -> stored vector, in CLIP's output shape [1, B, 512]. Unknown captions raise KeyError.
The model carries a buffer text_store_sha (saved in every checkpoint): stock MDM code refuses to
load such a checkpoint, and a model built on a different store refuses it too.
Without --text_store nothing changes.
"""
import hashlib
import json
import types
from pathlib import Path

import numpy as np
import torch

_STORES = {}
_installed = False
_allow_extras = False


class TextStore:
    def __init__(self, path, allow_extras=False):
        path = Path(path)
        manifest = json.loads((path / 'manifest.json').read_text())
        h = hashlib.sha256()
        with open(path / 'embeddings.npy', 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                h.update(chunk)
        if h.hexdigest() != manifest['sha256']:
            raise RuntimeError(f'text store {path}: embeddings.npy sha256 {h.hexdigest()[:12]} does not match '
                               f'its manifest ({manifest["sha256"][:12]}); rebuilt or edited after the fact?')
        self.sha256 = manifest['sha256']
        captions = json.loads((path / 'captions.json').read_text())
        E = np.load(path / 'embeddings.npy')
        if allow_extras and (path / 'extra_captions.json').exists():
            captions = captions + json.loads((path / 'extra_captions.json').read_text())
            E = np.concatenate([E, np.load(path / 'extra_embeddings.npy')])
        assert len(captions) == len(E)
        self.row = {c: i for i, c in enumerate(captions)}
        self.dim = E.shape[1]
        self._E = {'cpu': torch.from_numpy(E).float()}

    def lookup(self, texts, device='cpu'):
        try:
            idx = [self.row[t] for t in texts]
        except KeyError as e:
            raise KeyError(f'caption not in the text store: {e.args[0]!r}') from None
        key = str(device)
        if key not in self._E:
            self._E[key] = self._E['cpu'].to(device)
        return self._E[key][torch.tensor(idx, device=device)]


def get_store(path):
    key = (str(Path(path).resolve()), _allow_extras)
    if key not in _STORES:
        _STORES[key] = TextStore(path, allow_extras=_allow_extras)
    return _STORES[key]


def _encode_text(self, raw_text):
    """Replaces MDM.clip_encode_text: same output shape [1, B, D], float32, on the model's device."""
    return get_store(self.text_store).lookup(list(raw_text), self.embed_text.weight.device).unsqueeze(0)


def _check_store_sha(module, state_dict, prefix, *args):
    key = prefix + 'text_store_sha'
    if key in state_dict and not torch.equal(state_dict[key].to(module.text_store_sha.device), module.text_store_sha):
        theirs = bytes(state_dict[key].tolist()).decode()
        raise RuntimeError(f'checkpoint was trained on text store {theirs[:12]}, this model uses '
                           f'{bytes(module.text_store_sha.tolist()).decode()[:12]} ({module.text_store})')


def install(allow_extras=False):
    """Idempotent. allow_extras: also look up prompts added later with build_store.py add-extras
    (visualization only; training and benchmark evaluation never need it)."""
    global _installed, _allow_extras
    _allow_extras = allow_extras
    if _installed:
        _install_tokens(allow_extras)
        return
    import utils.parser_util as parser_util
    import utils.model_util as model_util
    from model.mdm import MDM

    stock_add_model_options = parser_util.add_model_options

    def add_model_options(parser):
        stock_add_model_options(parser)
        group = next(g for g in parser._action_groups if g.title == 'model')
        group.add_argument('--text_store', default='', type=str,
                           help='directory of precomputed text embeddings (experiments/text_encoder); '
                                'empty = encode with CLIP as usual')

    parser_util.add_model_options = add_model_options

    stock_get_model_args = model_util.get_model_args

    def get_model_args(args, data):
        out = stock_get_model_args(args, data)
        out['text_store'] = getattr(args, 'text_store', '') or ''
        return out

    model_util.get_model_args = get_model_args

    stock_init = MDM.__init__

    def __init__(self, *args, text_store='', text_proj='', **kwargs):
        stock_init(self, *args, **kwargs)  # unchanged: CLIP is loaded, so weights and random streams are stock
        if not text_store:
            return
        assert 'text' in self.cond_mode and self.text_encoder_type == 'clip', 'text store replaces the CLIP encoder only'
        store = get_store(text_store)
        assert store.dim == self.clip_dim == 512 or (text_proj and self.clip_dim == 512), \
            f'store dim {store.dim}; only 512-D stores fit the unchanged text layer (or use --text_proj, E005c)'
        del self.clip_model
        self.text_store = str(text_store)
        self.encode_text = types.MethodType(_encode_text, self)
        self.register_buffer('text_store_sha', torch.tensor(list(store.sha256.encode()), dtype=torch.uint8))
        self._register_load_state_dict_pre_hook(_check_store_sha, with_module=True)

    MDM.__init__ = __init__
    _installed = True
    _install_tokens(allow_extras)


def _install_tokens(allow_extras):
    """E005b: also add --text_tokens (experiments/text_tokens/text_tokens.py); E005c: --text_proj
    (experiments/text_proj/text_proj.py); E005d: --text_xattn (experiments/text_xattn/text_xattn.py);
    E006: --noise_scale (experiments/noise_scale/noise_scale.py); E007: --motion_rep (experiments/xyz_rep/motion_rep.py).
    All off by default."""
    import sys
    for d in ('text_tokens', 'text_proj', 'text_xattn', 'noise_scale', 'xyz_rep'):
        d = str(Path(__file__).resolve().parents[1] / d)
        if d not in sys.path:
            sys.path.insert(0, d)
    import text_tokens
    text_tokens.install(allow_extras)
    import text_proj
    text_proj.install()
    import text_xattn
    text_xattn.install()
    import noise_scale
    noise_scale.install()
    import motion_rep
    motion_rep.install()
