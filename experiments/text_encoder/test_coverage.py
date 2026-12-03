"""G3: every caption MDM can hand to encode_text during training and evaluation is in the store.
Run from baselines/mdm:  .venv/bin/python ../../experiments/text_encoder/test_coverage.py
"""
import json
import sys
from pathlib import Path

import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, '.')
from testlib import run  # noqa: E402

STORES = [ROOT / 'mdm_assets/text_store/qwen3-emb-4b/pca512', ROOT / 'mdm_assets/text_store/clip-vitb32-mdm']


def store_captions(d):
    return set(json.loads((d / 'captions.json').read_text()))


def loader_captions(split, mode):
    """Captions exactly as MDM's own HumanML3D dataset class stores them (what collate passes as y['text'])."""
    from data_loaders.get_data import get_dataset
    ds = get_dataset('humanml', num_frames=60 if mode == 'train' else None, split=split, hml_mode=mode)
    dd = ds.t2m_dataset.data_dict
    return {t['caption'] for v in dd.values() for t in v['text']}


def check(split, mode):
    caps = loader_captions(split, mode)
    for d in STORES:
        missing = caps - store_captions(d)
        assert not missing, f'{d.name}: {len(missing)} of {len(caps)} missing, e.g. {sorted(missing)[:3]!r}'
    return f'{len(caps)} distinct captions, all in both stores'


def test_train_split():
    return check('train', 'train')


def test_val_eval():
    return check('val', 'eval')


def test_test_eval():
    return check('test', 'eval')


def test_val_gt():
    return check('val', 'gt')


def test_loss_sets():
    sets = torch.load(ROOT / 'mdm_assets/save/loss_sets.pt', weights_only=False)
    caps = {t for batches in sets.values() if isinstance(batches, list) for b in batches for t in b['text']}
    assert caps, f'no captions found in loss_sets.pt (keys {list(sets)})'
    for d in STORES:
        missing = caps - store_captions(d)
        assert not missing, f'{d.name}: missing {sorted(missing)[:3]!r}'
    return f'{len(caps)} captions'


def test_visualization_prompts():
    prompts = {p['text'] for p in json.loads((ROOT / 'experiments/visualize/prompts.json').read_text())['prompts']}
    missing = prompts - store_captions(STORES[0])
    assert not missing, missing
    return f'{len(prompts)} prompts'


if __name__ == '__main__':
    run(globals(), 'coverage')
