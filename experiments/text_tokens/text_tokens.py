"""Per-token text conditioning for MDM (E005b; spec docs/superpowers/specs/2026-12-09-e005b-qwen-token-text-design.md).

Installed by experiments/text_encoder/text_store.install(), so every entry script that already supports
--text_store (training, evaluation, sampling) also gets one more model option:

    --text_tokens DIR   a per-token store (experiments/text_tokens/build_tokens.py), default '' = off

Off: MDM (and E005) are unchanged, byte for byte. On (requires --text_store, arch trans_enc, text only):
the transformer input goes from [cond, frame_1..frame_F] to [cond, text_1..text_T, frame_1..frame_F].
  * cond is unchanged: timestep embedding + E005's pooled text vector (decision D2).
  * frames keep exactly E005's sinusoidal positions (cond = 0, frames = 1..F): the encoding is applied
    before the text tokens are inserted, so a frame's position never depends on the caption length.
  * text tokens: stored PCA-512 vectors -> new Linear(512, 512) + learned position (64 x 512) + text type vector.
  * padding of shorter captions is masked as attention keys; frames stay unmasked, as in E003/E005.
  * CFG: the samples whose pooled vector MDM's mask_cond drops (training coin, or y['uncond']) also get
    every text token masked. The coin is read off mask_cond's output, so no extra random number is drawn.
  * the new layers are created after the stock model, from their own fixed seed with the global RNG state
    saved and restored, so every shared weight and every later random stream (data order) is E005's.
Only the frame outputs are returned, as in stock MDM.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

GPU_STORE_MAX_BYTES = 2 << 30   # stores larger than this stay on the CPU (memory-mapped)
MAX_TOKENS = 64          # cap per caption; longer captions keep their LAST 64 tokens (so <|endoftext|> stays)
NEW_LAYER_SEED = 5005    # seed for the new layers only
_STORES = {}
_allow_extras = False
_installed = False


class TokenStore:
    def __init__(self, path, allow_extras=False):
        path = Path(path)
        manifest = json.loads((path / 'manifest.json').read_text())
        h = hashlib.sha256()
        with open(path / 'tokens.npy', 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                h.update(chunk)
        if h.hexdigest() != manifest['sha256']:
            raise RuntimeError(f'token store {path}: tokens.npy sha256 does not match its manifest')
        self.sha256 = manifest['sha256']
        caps = json.loads((path / 'captions.json').read_text())
        off = np.load(path / 'offsets.npy')
        if (path / 'tokens.npy').stat().st_size > GPU_STORE_MAX_BYTES:
            self._init_cpu(path, caps, off, allow_extras)
            return
        self.cpu_mode = False
        T = np.load(path / 'tokens.npy')
        if allow_extras and (path / 'extra_captions.json').exists():
            ecaps = json.loads((path / 'extra_captions.json').read_text())
            eoff = np.load(path / 'extra_offsets.npy')
            caps = caps + ecaps
            off = np.concatenate([off, off[-1] + eoff[1:]])
            T = np.concatenate([T, np.load(path / 'extra_tokens.npy')])
        assert len(off) == len(caps) + 1 and off[-1] == len(T)
        self.row = {c: i for i, c in enumerate(caps)}
        self.dim = T.shape[1]
        self._T = {'cpu': torch.from_numpy(T)}          # float16
        self._off = {'cpu': torch.from_numpy(off)}

    def _init_cpu(self, path, caps, off, allow_extras):
        """Large stores (E005c's raw 2560-D tokens, 4.5 GB): memory-mapped, so training and evaluation
        processes share one copy in the page cache; rows are gathered on the CPU and only the batch moves."""
        self.cpu_mode = True
        self._parts = [(np.load(path / 'tokens.npy', mmap_mode='r'), off)]
        if allow_extras and (path / 'extra_captions.json').exists():
            caps = caps + json.loads((path / 'extra_captions.json').read_text())
            self._parts.append((np.load(path / 'extra_tokens.npy', mmap_mode='r'), np.load(path / 'extra_offsets.npy')))
        n_main = len(off) - 1
        self.row = {c: i for i, c in enumerate(caps)}
        self._where = lambda i: (0, i) if i < n_main else (1, i - n_main)
        self.dim = self._parts[0][0].shape[1]
        self._cache = None

    def _lookup_cpu(self, idx, device):
        key = (tuple(idx), str(device))
        if self._cache is not None and self._cache[0] == key:     # CFG / diffusion steps repeat the same batch
            return self._cache[1]
        spans = []
        for i in idx:
            part, j = self._where(i)
            T, off = self._parts[part]
            s, e = int(off[j]), int(off[j + 1])
            spans.append(T[max(s, e - MAX_TOKENS):e])               # keep the last MAX_TOKENS tokens
        L = max(len(x) for x in spans)
        tok = np.zeros((len(idx), L, self.dim), dtype=np.float16)
        pad = np.ones((len(idx), L), dtype=bool)
        for b, x in enumerate(spans):
            tok[b, :len(x)] = x
            pad[b, :len(x)] = False
        out = (torch.from_numpy(tok).to(device).float().permute(1, 0, 2).contiguous(), torch.from_numpy(pad).to(device))
        self._cache = (key, out)
        return out

    def lookup(self, texts, device):
        """-> tokens [T, B, D] float32 (zeros at padding), pad [B, T] bool (True = padding)."""
        try:
            idx = [self.row[t] for t in texts]
        except KeyError as e:
            raise KeyError(f'caption not in the token store: {e.args[0]!r}') from None
        if self.cpu_mode:
            return self._lookup_cpu(idx, device)
        key = str(device)
        if key not in self._T:
            self._T[key] = self._T['cpu'].to(device)
            self._off[key] = self._off['cpu'].to(device)
        T, off = self._T[key], self._off[key]
        i = torch.tensor(idx, device=device)
        start, end = off[i], off[i + 1]
        n = (end - start).clamp(max=MAX_TOKENS)
        start = end - n                                   # keep the last MAX_TOKENS tokens
        L = int(n.max())
        ar = torch.arange(L, device=device)
        pad = ar[None] >= n[:, None]                      # [B, L]
        rows = (start[:, None] + ar[None]).clamp(max=len(T) - 1)
        tok = T[rows].float().masked_fill(pad[..., None], 0.)
        return tok.permute(1, 0, 2).contiguous(), pad


def get_store(path):
    key = (str(Path(path).resolve()), _allow_extras)
    if key not in _STORES:
        _STORES[key] = TokenStore(path, allow_extras=_allow_extras)
    return _STORES[key]


def _check_sha(module, state_dict, prefix, *args):
    key = prefix + 'text_tokens_sha'
    if key in state_dict and not torch.equal(state_dict[key].to(module.text_tokens_sha.device), module.text_tokens_sha):
        raise RuntimeError('checkpoint was trained on a different token store than ' + module.text_tokens)


def _forward(self, x, timesteps, y=None):
    """MDM.forward for trans_enc + text with the token sequence inserted (see module docstring)."""
    bs, njoints, nfeats, nframes = x.shape
    time_emb = self.embed_timestep(timesteps)                                     # [1, bs, d]
    force_mask = y.get('uncond', False)
    enc_text = y['text_embed'] if 'text_embed' in y.keys() else self.encode_text(y['text'])
    masked = self.mask_cond(enc_text, force_mask=force_mask)                     # stock coin, stock RNG use
    dropped = masked[0].abs().sum(-1) == 0                                        # [bs] text dropped (CFG)
    emb = self.embed_text(masked) + time_emb                                      # emb_policy 'add', as stock

    x = self.input_process(x)                                                     # [F, bs, d]
    xseq = self.sequence_pos_encoder(torch.cat((emb, x), axis=0))                # E005's positions, unchanged

    tok, pad = get_store(self.text_tokens).lookup(list(y['text']), x.device)    # [T, bs, 512], [bs, T]
    T = tok.shape[0]
    if getattr(self, 'proj_tokens', None) is not None:                            # E005c: learned 2560 -> 512
        from text_proj import project_tokens
        tok = project_tokens(self, tok)
    t = self.embed_text_tokens(tok) + self.text_pos[:T, None] + self.text_type   # [T, bs, d]
    pad = pad | dropped[:, None]
    seq = torch.cat((xseq[:1], t, xseq[1:]), axis=0)
    frames_mask = torch.zeros(bs, nframes, dtype=torch.bool, device=x.device)
    if self.mask_frames and y['mask'].shape[-1] > 1:
        frames_mask = torch.logical_not(y['mask'][..., :nframes].squeeze(1).squeeze(1)).to(device=x.device)
    key_mask = torch.cat((torch.zeros(bs, 1, dtype=torch.bool, device=x.device), pad, frames_mask), dim=1)
    output = self.seqTransEncoder(seq, src_key_padding_mask=key_mask)[1 + T:]    # frames only
    return self.output_process(output)


def install(allow_extras=False):
    """Called by text_store.install(); idempotent."""
    global _installed, _allow_extras
    _allow_extras = allow_extras
    if _installed:
        return
    import utils.parser_util as parser_util
    import utils.model_util as model_util
    from model.mdm import MDM

    stock_add_model_options = parser_util.add_model_options

    def add_model_options(parser):
        stock_add_model_options(parser)
        group = next(g for g in parser._action_groups if g.title == 'model')
        group.add_argument('--text_tokens', default='', type=str,
                           help='per-token text store (experiments/text_tokens, E005b); empty = off')

    parser_util.add_model_options = add_model_options

    stock_get_model_args = model_util.get_model_args

    def get_model_args(args, data):
        out = stock_get_model_args(args, data)
        out['text_tokens'] = getattr(args, 'text_tokens', '') or ''
        return out

    model_util.get_model_args = get_model_args

    stock_init = MDM.__init__

    def __init__(self, *args, text_tokens='', **kwargs):
        stock_init(self, *args, **kwargs)
        if not text_tokens:
            return
        assert getattr(self, 'text_store', ''), '--text_tokens needs --text_store (D2: the pooled vector stays)'
        assert self.arch == 'trans_enc' and self.cond_mode == 'text' and self.emb_policy == 'add'
        assert not self.is_prefix_comp and not getattr(self, 'multi_target_cond', False)
        store = get_store(text_tokens)
        rng = torch.get_rng_state()
        torch.manual_seed(NEW_LAYER_SEED)
        in_dim = 512 if kwargs.get('text_proj') else store.dim   # E005c: raw 2560-D store, projected to 512 first
        self.embed_text_tokens = nn.Linear(in_dim, self.latent_dim)
        self.text_pos = nn.Parameter(torch.randn(MAX_TOKENS, self.latent_dim) * 0.02)
        self.text_type = nn.Parameter(torch.randn(self.latent_dim) * 0.02)
        torch.set_rng_state(rng)
        self.text_tokens = str(text_tokens)
        self.register_buffer('text_tokens_sha', torch.tensor(list(store.sha256.encode()), dtype=torch.uint8))
        self._register_load_state_dict_pre_hook(_check_sha, with_module=True)

    MDM.__init__ = __init__

    stock_forward = MDM.forward

    def forward(self, x, timesteps, y=None):
        if getattr(self, 'text_tokens', ''):
            return _forward(self, x, timesteps, y)
        return stock_forward(self, x, timesteps, y)

    MDM.forward = forward
    _installed = True
