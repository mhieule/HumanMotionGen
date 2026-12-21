"""Noise scale s for MDM's diffusion (E006; spec docs/superpowers/specs/2026-12-16-e006-noise-scale-design.md).

Installed by experiments/text_encoder/text_store.install() (after the E005 options), so every entry script
that supports E005-E005d also gets one more model option:

    --noise_scale S   default 1 (stock MDM, byte for byte)

With S != 1 the diffusion runs on the normalised motion divided by S:
    training:  x0' = x0 / S,  x_t = sqrt(abar_t) x0' + sqrt(1 - abar_t) eps,  the model predicts x0'
               (MDM's x0 target, unchanged), loss = S^2 * MSE(x0'_pred, x0') = the data-space x0 MSE, so the
               loss weighting over timesteps and the logged loss values stay comparable to E005d.
    sampling:  start from N(0, I) as always, run the unchanged 50-step DDPM loop, multiply the result by S.
Written in data units this is x_t = S * (sqrt(abar_t) x0 + S sqrt(1 - abar_t) eps) / S: the source noise is S
times larger relative to the data (MotionSpaceFlow's "source scale"), i.e. every timestep's SNR is divided by
S^2 (log-SNR shifted by -2 ln S; SD3's resolution shift). Only the noise level the network sees changes.

The model carries a buffer noise_scale (saved in every checkpoint) when S != 1: stock MDM code refuses to load
such a checkpoint (unexpected key), a model built with S = 1 refuses it, and a model built with another S
refuses it too. The diffusion takes S from the same args, so model and sampler cannot disagree silently.
"""
import torch

_installed = False


def _check_scale(module, state_dict, prefix, *args):
    key = prefix + 'noise_scale'
    if key in state_dict and float(state_dict[key]) != float(module.noise_scale):
        raise RuntimeError(f'checkpoint was trained with --noise_scale {float(state_dict[key])}, '
                           f'this model uses {float(module.noise_scale)}')


def scale_diffusion(diffusion, s):
    """Wrap one diffusion object's training_losses and sampling loops (instance attributes; class untouched)."""
    s = float(s)
    if s == 1.0:
        return diffusion
    stock_losses = diffusion.training_losses
    stock_p = diffusion.p_sample_loop
    stock_ddim = diffusion.ddim_sample_loop

    def training_losses(model, x_start, t, model_kwargs=None, noise=None, dataset=None):
        assert not any(getattr(diffusion, k) for k in ('lambda_rcxyz', 'lambda_vel', 'lambda_vel_rcxyz', 'lambda_fc',
                                                          'lambda_root_vel', 'lambda_target_loc')), \
            'geometric losses would see scaled motion; not supported with --noise_scale'
        terms = stock_losses(model, x_start / s, t, model_kwargs=model_kwargs, noise=noise, dataset=dataset)
        return {k: v * s ** 2 if k in ('loss', 'rot_mse') else v for k, v in terms.items()}

    def sampler(stock):
        def loop(model, shape, *args, **kw):
            assert kw.get('init_image') is None and not kw.get('skip_timesteps'), 'editing not supported'
            # clipping x0 to [-1, 1] would clip at +-1/S in data units; every caller in this repo passes False
            assert kw.get('clip_denoised') is False and kw.get('denoised_fn') is None, 'pass clip_denoised=False'
            out = stock(model, shape, *args, **kw)
            return [o * s for o in out] if isinstance(out, list) else out * s
        return loop

    diffusion.training_losses = training_losses
    diffusion.p_sample_loop = sampler(stock_p)
    diffusion.ddim_sample_loop = sampler(stock_ddim)
    diffusion.noise_scale = s
    return diffusion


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
        group.add_argument('--noise_scale', default=1.0, type=float,
                           help='E006: diffuse the normalised motion divided by this (= noise S times larger '
                                'relative to the data; SNR / S^2). 1 = stock MDM')

    parser_util.add_model_options = add_model_options

    stock_get_model_args = model_util.get_model_args

    def get_model_args(args, data):
        out = stock_get_model_args(args, data)
        out['noise_scale'] = float(getattr(args, 'noise_scale', 1.0))
        return out

    model_util.get_model_args = get_model_args

    stock_create = model_util.create_gaussian_diffusion   # looked up at call time by create_model_and_diffusion

    def create_gaussian_diffusion(args):
        return scale_diffusion(stock_create(args), getattr(args, 'noise_scale', 1.0))

    model_util.create_gaussian_diffusion = create_gaussian_diffusion

    stock_init = MDM.__init__   # already wrapped by the E005 modules

    def __init__(self, *args, noise_scale=1.0, **kwargs):
        stock_init(self, *args, **kwargs)
        if float(noise_scale) == 1.0:
            return
        assert noise_scale > 0
        self.register_buffer('noise_scale', torch.tensor(float(noise_scale)))
        self._register_load_state_dict_pre_hook(_check_scale, with_module=True)

    MDM.__init__ = __init__
    _installed = True
