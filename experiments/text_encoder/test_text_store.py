"""Checks of the text-store extension (spec section 3, gates G1 and G6). Run from baselines/mdm:
    .venv/bin/python ../../experiments/text_encoder/test_text_store.py [test_name ...]
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, '.')
from testlib import run  # noqa: E402
import text_store  # noqa: E402

text_store.install()

from utils.fixseed import fixseed  # noqa: E402
from utils import dist_util  # noqa: E402
from utils.model_util import create_model_and_diffusion, load_model_wo_clip  # noqa: E402

PCA = ROOT / 'mdm_assets/text_store/qwen3-emb-4b/pca512'
E003 = ROOT / 'mdm_assets/save/E003_mdm50_baseline'
E003_ARGS = json.loads((E003 / 'args.json').read_text())
NO_DATA = SimpleNamespace(dataset=SimpleNamespace())


def build(store='', seed=10):
    fixseed(seed)
    return create_model_and_diffusion(SimpleNamespace(**{**E003_ARGS, 'text_store': str(store)}), NO_DATA)[0]


def store_rows(texts, store=PCA):
    caps = json.loads((store / 'captions.json').read_text())
    E = np.load(store / 'embeddings.npy', mmap_mode='r')
    row = {c: i for i, c in enumerate(caps)}
    return torch.from_numpy(np.stack([E[row[t]] for t in texts]))


def test_parser_default_is_stock():
    from utils.parser_util import train_args
    argv = sys.argv
    sys.argv = ['x', '--save_dir', '/tmp/unused']
    try:
        a = train_args()
    finally:
        sys.argv = argv
    assert a.text_store == '', a.text_store
    sys.argv = ['x', '--save_dir', '/tmp/unused', '--text_store', str(PCA)]
    try:
        assert train_args().text_store == str(PCA)
    finally:
        sys.argv = argv
    return '--text_store parsed, default empty'


def test_default_is_stock():
    model = build('')
    assert hasattr(model, 'clip_model') and not hasattr(model, 'text_store')
    assert 'text_store_sha' not in model.state_dict()
    ref = torch.load(E003 / 'model000000000.pt', map_location='cpu')['model']
    assert {k for k in model.state_dict() if not k.startswith('clip_model.')} == set(ref)
    return 'no option -> stock CLIP model, same keys as E003'


# E003's model000000000.pt is written after the first optimizer step (training_loop saves after
# run_step), and Adam's first step moves each weight by at most lr = 1e-4. So "same start" means:
# within ADAM_STEP of that checkpoint (a different initialisation is off by ~1e-2), and bit-identical
# to a stock build made in the same order.
ADAM_STEP = 1.001e-4  # + float32 rounding on large weights (measured max 1.00017e-4, median 0.99994e-4)


def test_same_start():
    """G1: the train_mdm order (seed -> data loader -> model) with the Qwen store gives exactly E003's
    starting weights and leaves every random stream where a stock build leaves it."""
    from data_loaders.get_data import get_dataset_loader
    a = SimpleNamespace(**{**E003_ARGS, 'text_store': str(PCA)})
    dist_util.setup_dist(a.device)
    states = {}
    for name, store in [('stock', ''), ('qwen', str(PCA))]:
        fixseed(a.seed)
        get_dataset_loader(name=a.dataset, batch_size=a.batch_size, num_frames=a.num_frames,
                           fixed_len=a.pred_len + a.context_len, pred_len=a.pred_len, device=dist_util.dev())
        model = create_model_and_diffusion(SimpleNamespace(**{**E003_ARGS, 'text_store': store}), NO_DATA)[0]
        states[name] = (torch.get_rng_state(), np.random.get_state()[1].copy(), model.state_dict())
    ref = torch.load(E003 / 'model000000000.pt', map_location='cpu')['model']
    sd, stock = states['qwen'][2], states['stock'][2]
    assert set(sd) - {'text_store_sha'} == set(ref), set(sd) ^ set(ref)
    bad = [k for k in ref if not torch.equal(sd[k], stock[k])]
    assert not bad, f'differ from the stock build: {bad[:5]}'
    gap = max((stock[k].cpu().float() - ref[k].float()).abs().max().item() for k in ref)
    assert gap <= ADAM_STEP, f'stock-order build is {gap:.2e} from E003 step 0 (more than one Adam step)'
    assert torch.equal(states['stock'][0], states['qwen'][0]), 'torch RNG differs after build'
    assert np.array_equal(states['stock'][1], states['qwen'][1]), 'numpy RNG differs after build'
    return f'{len(ref)} tensors identical to a stock build, which is {gap:.2e} from E003 step 0 (one Adam step); RNG identical'


def test_no_clip():
    model = build(PCA)
    assert not hasattr(model, 'clip_model')
    assert not any(k.startswith('clip_model.') for k in model.state_dict())
    return 'CLIP removed'


def test_lookup_matches_store():
    model = build(PCA)
    texts = ['a person walks forward.', 'a person jumps up and down.']
    for dev in ['cpu', 'cuda']:
        model.to(dev)
        out = model.encode_text(texts)
        assert out.shape == (1, 2, 512) and out.dtype == torch.float32 and out.device.type == dev, (out.shape, out.device)
        assert torch.equal(out[0].cpu(), store_rows(texts)), 'lookup != store rows'
    return 'shape [1, B, 512], float32, on the model device, equal to the store rows'


def test_forward_runs():
    model = build(PCA)
    model.to('cuda')
    x = torch.randn(2, 263, 1, 60, device='cuda')
    y = {'text': ['a person walks forward.', 'a person jumps up and down.'],
         'mask': torch.ones(2, 1, 1, 60, dtype=torch.bool, device='cuda'), 'lengths': torch.tensor([60, 60])}
    out = model(x, torch.tensor([3, 40], device='cuda'), y)
    assert out.shape == x.shape and torch.isfinite(out).all()
    return 'forward pass OK'


def test_ema_copy_keeps_lookup():
    import copy
    model = build(PCA)
    avg = copy.deepcopy(model)
    assert torch.equal(avg.encode_text(['a person walks forward.']), model.encode_text(['a person walks forward.']))
    assert avg.encode_text.__self__ is avg, 'deep copy still bound to the original model'
    return 'deep copy (EMA model) looks up through itself'


def test_missing_caption():
    model = build(PCA)
    try:
        model.encode_text(['a person walks forward.', 'zz no such caption zz'])
    except KeyError as e:
        assert 'zz no such caption zz' in str(e)
        return 'KeyError names the caption'
    raise AssertionError('unknown caption did not raise')


def test_guard_stock_loader():
    """G6: an E005 checkpoint cannot be loaded into a CLIP model, and a CLIP checkpoint not into an E005 model."""
    sd = build(PCA).state_dict()
    for target, state in [(build(''), sd), (build(PCA), torch.load(E003 / 'model000000000.pt', map_location='cpu')['model'])]:
        try:
            load_model_wo_clip(target, dict(state))
        except AssertionError:
            continue
        raise AssertionError('mixing a store checkpoint and a CLIP model did not fail')
    load_model_wo_clip(build(PCA), dict(sd))  # the matching pair loads
    return 'both mixes refused, matching pair loads'


def test_guard_other_store():
    clip_store = ROOT / 'mdm_assets/text_store/clip-vitb32-mdm'
    sd = build(clip_store).state_dict()
    try:
        load_model_wo_clip(build(PCA), dict(sd))
    except RuntimeError as e:
        assert 'text store' in str(e).lower(), e
        return 'checkpoint from another store refused'
    raise AssertionError('checkpoint trained on another store loaded silently')


def test_hash_mismatch():
    tmp = Path(tempfile.mkdtemp())
    try:
        for f in ['embeddings.npy', 'captions.json', 'manifest.json']:
            shutil.copy(PCA / f, tmp / f)
        E = np.load(tmp / 'embeddings.npy')
        E[0, 0] += 1
        np.save(tmp / 'embeddings.npy', E)
        try:
            build(tmp)
        except RuntimeError as e:
            assert 'sha256' in str(e)
            return 'edited store refused'
        raise AssertionError('edited store accepted')
    finally:
        shutil.rmtree(tmp)


if __name__ == '__main__':
    run(globals(), 'text_store')
