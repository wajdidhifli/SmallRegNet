"""Thesis-aligned reference AE/VAE; no data loading or study fitting.

Network matrices are target x regulator. Latents represent TF coordinates,
not edge uncertainty. Model/noise parameters are learned on reference data only.
"""
import math
import numpy as np
import torch
from torch import nn

DEFAULT_PRIOR_STD = math.sqrt(0.1)
DEFAULT_OBSERVATION_STD = 0.1
DEFAULT_ENCODER_MODE = 'free'
DEFAULT_TRAINING_STEPS = 10000
DEFAULT_WARMUP_STEPS = 200
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_SEED = 20261118


def linear_warmup_beta_schedule(steps, warmup_steps=DEFAULT_WARMUP_STEPS):
    """Return the manuscript linear beta warm-up followed by unit KL weight."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError('Positive integer steps required')
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
        raise ValueError('Nonnegative integer warmup_steps required')
    ramp_len = min(steps, warmup_steps)
    if ramp_len == 0:
        return np.ones(steps, dtype=float)
    return np.concatenate([np.linspace(0.0, 1.0, ramp_len), np.ones(steps - ramp_len, dtype=float)])


def _prior(weights, tolerance):
    w = torch.as_tensor(weights)
    if not w.is_floating_point():
        w = w.to(torch.get_default_dtype())
    if w.ndim != 2 or not w.numel() or not torch.isfinite(w).all():
        raise ValueError('Finite nonempty target x TF prior required')
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Nonnegative support tolerance required')
    return w.detach().clone(), (w.abs() > tolerance).to(w.dtype)


def _inputs(x, r, nt, nr):
    if (x.ndim != 2 or r.ndim != 2 or not len(x) or len(x) != len(r)
            or x.shape[1] != nt or r.shape[1] != nr):
        raise ValueError('Expected matched sample x target and sample x TF tensors')
    if not torch.isfinite(x).all() or not torch.isfinite(r).all():
        raise ValueError('Finite expression required')


class ReferenceAE(nn.Module):
    """Thesis Eqs.7–9: deterministic masked encoder and masked decoder."""
    def __init__(self, prior, *, support_tolerance=1e-6):
        super().__init__()
        w, mask = _prior(prior, support_tolerance)
        self.register_buffer('reference_prior', w)
        self.register_buffer('support', mask)
        self.attention = nn.Parameter(w.clone())
        self.decoder_weight = nn.Parameter(w.T.clone())

    def encode(self, x):
        return x @ (self.attention.sigmoid()*self.support)

    def decode(self, z):
        return z @ (self.decoder_weight*self.support.T)

    def learned_weights(self):
        return (self.decoder_weight*self.support.T).T

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    def objective(self, x, r, *, alignment_weight):
        _inputs(x, r, *self.reference_prior.shape)
        if not math.isfinite(alignment_weight) or alignment_weight < 0:
            raise ValueError('Nonnegative alignment weight required')
        reconstruction, z = self(x)
        # Per-sample sums: dimensions and weight convention are explicit.
        reconstruction_loss = (reconstruction-x).square().sum(dim=1).mean()
        alignment = (z-r).square().sum(dim=1).mean()
        return {'loss': reconstruction_loss+alignment_weight*alignment,
                'reconstruction': reconstruction_loss, 'alignment': alignment}


class ReferenceVAE(ReferenceAE):
    """Eqs.10–15 with a proper Gaussian reconstruction likelihood.

    prior_std is epsilon_prior (STANDARD DEVIATION in thesis Eq.12).
    Posterior variance is diagonal and shared across patients, as in the legacy
    code. Observation variance is one learned scalar shared across genes.
    Free encoder mode changes only the mean encoder; decoder remains masked.
    """
    def __init__(self, prior, *, prior_std, observation_std, encoder_mode='masked',
                 support_tolerance=1e-6):
        super().__init__(prior, support_tolerance=support_tolerance)
        if (not math.isfinite(prior_std) or prior_std <= 0
                or not math.isfinite(observation_std) or observation_std <= 0):
            raise ValueError('Positive finite prior/observation standard deviations required')
        if encoder_mode not in ('masked', 'free'):
            raise ValueError('Encoder mode must be masked or free')
        self.encoder_mode = encoder_mode
        self.encoder_weight = nn.Parameter(self.reference_prior.clone())
        if encoder_mode == 'free':
            # No dormant trainable gate in the free mode.
            self.register_parameter('attention', None)
        self.posterior_logvar = nn.Parameter(self.reference_prior.new_zeros(self.support.shape[1]))
        self.log_observation_variance = nn.Parameter(self.reference_prior.new_tensor(2*math.log(observation_std)))
        self.register_buffer('prior_variance', self.reference_prior.new_tensor(prior_std**2))

    @property
    def observation_variance(self):
        return self.log_observation_variance.exp()

    def encode(self, x):
        weight = self.encoder_weight
        if self.encoder_mode == 'masked':
            weight = weight*self.attention.sigmoid()*self.support
        mean = x@weight
        return mean, self.posterior_logvar.expand_as(mean)

    def forward(self, x):
        mean, logvar = self.encode(x)
        z = mean+torch.exp(.5*logvar)*torch.randn_like(mean) if self.training else mean
        return self.decode(z), mean, logvar

    def conditional_predictive_moments(self, regulators):
        """Exact marginal gene means/variances under p(X|R), diagnostic API.

        Integrates p(z|R), NOT q(z|X). For a linear decoder the gene variance is
        observation_variance + prior_variance * sum_TFs(weight**2).
        This does not change the thesis scorer or imply empirical calibration.
        Cross-gene covariances also exist; only marginal variances are returned.
        """
        if (regulators.ndim != 2 or regulators.shape[1] != self.reference_prior.shape[1]
                or not torch.isfinite(regulators).all()):
            raise ValueError('Finite sample x TF expression required')
        weights = self.learned_weights()
        variance = self.observation_variance+self.prior_variance*weights.square().sum(dim=1)
        return self.decode(regulators), variance

    def expected_reconstruction_mse(self, x):
        """Exact E_q[mean((X-Decoder(z))^2)] for the linear decoder."""
        mean, _ = self.encode(x)
        weights = self.learned_weights()
        latent_variance = self.posterior_logvar.exp() @ weights.square().T
        return (x-self.decode(mean)).square().mean()+latent_variance.mean()

    @torch.no_grad()
    def profile_observation_variance(self, x):
        """Exact conditional MLE of the shared noise, not an extra parameter."""
        mse = self.expected_reconstruction_mse(x)
        if not torch.isfinite(mse) or mse <= 0:
            raise FloatingPointError('No positive finite conditional noise optimum')
        self.log_observation_variance.copy_(mse.log())
        return mse

    def expected_objective(self, x, r, *, beta):
        """Same ELBO as objective(), with exact integration instead of sampling.

        Valid because decoder is linear and q is diagonal Gaussian. Does not
        replace z with its mean: posterior variance contributes to expected NLL.
        """
        _inputs(x, r, *self.reference_prior.shape)
        if not math.isfinite(beta) or beta < 0:
            raise ValueError('Nonnegative finite KL weight required')
        mean, logvar = self.encode(x)
        weights = self.learned_weights()
        mse = (x-self.decode(mean)).square().mean()+(self.posterior_logvar.exp()@weights.square().T).mean()
        nll = .5*x.shape[1]*(mse/self.observation_variance
                           +self.log_observation_variance+math.log(2*math.pi))
        kl = .5*((logvar.exp()+(mean-r).square())/self.prior_variance
                  -1+self.prior_variance.log()-logvar)
        kl = kl.sum(dim=1).mean()
        return {'loss': nll+beta*kl, 'nll': nll, 'kl': kl}

    def objective(self, x, r, *, beta):
        _inputs(x, r, *self.reference_prior.shape)
        if not math.isfinite(beta) or beta < 0:
            raise ValueError('Nonnegative finite KL weight required')
        if (not torch.isfinite(self.observation_variance)
                or self.observation_variance <= 0 or not torch.isfinite(self.prior_variance)
                or self.prior_variance <= 0):
            raise ValueError('Variance underflow/overflow: check parameter scale')
        reconstruction, mean, logvar = self(x)
        # Monte Carlo expected NLL: one latent sample in train mode. Sum over
        # target dimensions, average over patients, including Gaussian constant.
        nll = .5*((reconstruction-x).square()/self.observation_variance
                   + self.log_observation_variance+math.log(2*math.pi))
        nll = nll.sum(dim=1).mean()
        kl = .5*((logvar.exp()+(mean-r).square())/self.prior_variance
                  - 1+self.prior_variance.log()-logvar)
        kl = kl.sum(dim=1).mean()
        return {'loss': nll+beta*kl, 'nll': nll, 'kl': kl}


@torch.no_grad()
def gene_residual_scores(model, regulators, targets, *, variance, path='measured'):
    """Same scoring function for AE/VAE; caller specifies a frozen reference scale.

    Primary VAE scoring uses full_predictive_gene_scores below. For a controlled
    AE/VAE path comparison pass the same reference-only scalar/vector to both.
    Explicit scalar observation variance retains the historical thesis statistic.
    This function never updates weights/noise and returns one score per target.
    Inferred-path scoring is an explicit ablation, not held-out prediction when
    the target being scored also enters the encoder.
    """
    _inputs(targets, regulators, *model.reference_prior.shape)
    scale = torch.as_tensor(variance, dtype=targets.dtype, device=targets.device)
    if (scale.ndim != 0 and scale.shape != (targets.shape[1],)) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Positive finite scalar or target-aligned variance vector required')
    if path == 'measured':
        latent = regulators
    elif path == 'inferred':
        encoded = model.encode(targets)
        latent = encoded[0] if isinstance(encoded, tuple) else encoded
    else:
        raise ValueError('Scoring path must be measured or inferred')
    return (targets-model.decode(latent)).square().mean(dim=0)/scale


@torch.no_grad()
def full_predictive_gene_scores(model, regulators, targets):
    """PI-approved marginal predictive-variance score, conditioning only on R.

    Variance = sigma_obs^2 + prior_std^2 * sum_TF(masked_decoder_weight^2).
    No posterior inferred from tested targets enters the mean or denominator.
    This is a normalized residual statistic, not a calibrated hypothesis test.
    """
    _inputs(targets, regulators, *model.reference_prior.shape)
    _, variance = model.conditional_predictive_moments(regulators)
    return gene_residual_scores(model, regulators, targets, variance=variance)


@torch.no_grad()
def raw_residual_scores(model, regulators, targets):
    """Unnormalized decoder squared residual score per target gene."""
    return gene_residual_scores(model, regulators, targets, variance=1.0)


def fit_reference(model, targets, regulators, *, steps, learning_rate, seed,
                  beta_schedule=None, alignment_weight=None, progress=None,
                  vae_estimator="sampled", noise_optimizer="adam"):
    """Small explicit CPU training helper; caller supplies reference data ONLY.

    No splitting, preprocessing, early stopping, tuning or experiment dispatch.
    Defaults reproduce sampled-ELBO/Adam history. Optional analytic integration
    and profiled noise optimize the same linear-Gaussian ELBO without new model
    parameters. Log-variance remains a checkpoint parameter in both modes.
    VAE beta schedule is explicit and has one nonnegative value per step; AE
    alignment weight is explicit. RNG state and incoming train/eval mode restore.
    """
    _inputs(targets, regulators, *model.reference_prior.shape)
    if targets.device.type != 'cpu' or model.reference_prior.device.type != 'cpu':
        raise ValueError('This reproducible helper supports CPU training only')
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError('Positive integer training step count required')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Positive learning rate required')
    vae = isinstance(model, ReferenceVAE)
    if vae_estimator not in ('sampled', 'analytic') or noise_optimizer not in ('adam', 'profiled_mle'):
        raise ValueError('Unknown ELBO estimator or noise optimizer')
    if not vae and (vae_estimator != 'sampled' or noise_optimizer != 'adam'):
        raise ValueError('VAE optimization options do not apply to the AE')
    if vae:
        if beta_schedule is None or alignment_weight is not None:
            raise ValueError('VAE requires beta schedule, not AE alignment weight')
        schedule = torch.as_tensor(beta_schedule)
        if schedule.shape != (steps,) or not torch.isfinite(schedule).all() or (schedule < 0).any():
            raise ValueError('One finite nonnegative beta per training step required')
    elif beta_schedule is not None or alignment_weight is None:
        raise ValueError('AE requires alignment weight, not beta schedule')
    incoming_mode, history = model.training, []
    profile_noise = vae and noise_optimizer == 'profiled_mle'
    noise_requires_grad = model.log_observation_variance.requires_grad if vae else None
    parameters = [p for name,p in model.named_parameters()
                  if not (profile_noise and name == 'log_observation_variance')]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    try:
        model.train()
        if profile_noise:
            model.log_observation_variance.requires_grad_(False)
            model.profile_observation_variance(targets)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for step in range(steps):
                model.zero_grad(set_to_none=True)
                if vae:
                    objective = model.expected_objective if vae_estimator == 'analytic' else model.objective
                    terms = objective(targets, regulators, beta=float(schedule[step]))
                else:
                    terms = model.objective(targets, regulators, alignment_weight=alignment_weight)
                if not torch.isfinite(terms['loss']):
                    raise FloatingPointError('Nonfinite reference objective')
                terms['loss'].backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('Nonfinite reference gradient')
                optimizer.step()
                if profile_noise:
                    model.profile_observation_variance(targets)
                history.append({name: float(value.detach()) for name, value in terms.items()})
                if progress is not None:
                    progress(step+1, history[-1])
    finally:
        if vae:
            model.log_observation_variance.requires_grad_(noise_requires_grad)
        model.train(incoming_mode)
    return history


def adapt_with_reference_scores(model, regulators, targets, *, anchor_prior,
                                variance=None, z_threshold, strength_scale,
                                allow_new_edges, adaptive_gamma=0., epsilon=1e-8):
    """Connect frozen reference scoring to the existing L2 adapter.

    Explicit anchor_prior distinguishes untouched inferred weights from the
    trained reference decoder. Never silently replace one by the other.
    The score-to-anchor rule is thesis Eq.19. All model parameters stay frozen.
    Default scoring uses full predictive variance. An explicit variance requests
    a named historical/common-scale ablation; the primary runner does not use it.
    """
    import numpy as np
    from .adaptation import anchored_l2, select_genes
    if (not math.isfinite(strength_scale) or strength_scale <= 0
            or not math.isfinite(epsilon) or epsilon <= 0):
        raise ValueError('Positive anchor scale and epsilon required')
    source = model.reference_prior
    r = torch.as_tensor(regulators, dtype=source.dtype, device=source.device)
    x = torch.as_tensor(targets, dtype=source.dtype, device=source.device)
    scores = (full_predictive_gene_scores(model, r, x) if variance is None
              else gene_residual_scores(model, r, x, variance=variance)).cpu().numpy()
    chosen = select_genes(scores, z_threshold=z_threshold)
    mu = strength_scale/(np.log1p(scores)+epsilon)
    after = anchored_l2(r.cpu().numpy(), x.cpu().numpy(), anchor_prior, chosen,
                        strength=mu, allow_new_edges=allow_new_edges,
                        adaptive_gamma=adaptive_gamma, epsilon=epsilon)
    return {'weights': after, 'scores': scores, 'selected': chosen, 'strengths': mu}
