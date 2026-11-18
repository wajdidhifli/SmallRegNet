import numpy as np
import pytest
torch = pytest.importorskip('torch')
from smallregnet.reference_models import (ReferenceAE, ReferenceVAE,
    gene_residual_scores, fit_reference, adapt_with_reference_scores)


def fixture(mode='masked'):
    w = torch.tensor([[1., 0.], [0., -1.], [.5, .5]], dtype=torch.float64)
    m = ReferenceVAE(w, prior_std=.4, observation_std=.7, encoder_mode=mode)
    x = torch.tensor([[1., 2., 3.], [-1., 1., 0.]], dtype=w.dtype)
    r = torch.tensor([[1., 2.], [0., -1.]], dtype=w.dtype)
    return m, x, r


def test_gaussian_likelihood_and_conditional_kl_match_torch_distributions():
    m, x, r = fixture()
    m.eval()
    reconstruction, mean, logvar = m(x)
    terms = m.objective(x, r, beta=.3)
    nll = -torch.distributions.Normal(reconstruction, m.observation_variance.sqrt()).log_prob(x).sum(1).mean()
    q = torch.distributions.Normal(mean, (.5*logvar).exp())
    p = torch.distributions.Normal(r, m.prior_variance.sqrt())
    kl = torch.distributions.kl_divergence(q, p).sum(1).mean()
    torch.testing.assert_close(terms['nll'], nll)
    torch.testing.assert_close(terms['kl'], kl)
    torch.testing.assert_close(terms['loss'], nll+.3*kl)
    assert m.prior_variance.item() == pytest.approx(.4**2)


def test_observation_noise_has_correct_nonzero_gradient():
    m, x, r = fixture()
    m.eval()
    reconstruction, _, _ = m(x)
    m.objective(x, r, beta=1.)['loss'].backward()
    expected = .5*(x.shape[1]-(reconstruction-x).square().sum(1).mean()/m.observation_variance)
    torch.testing.assert_close(m.log_observation_variance.grad, expected)
    assert abs(m.log_observation_variance.grad.item()) > 1e-6


@pytest.mark.parametrize('mode', ['masked', 'free'])
def test_decoder_mask_and_encoder_modes(mode):
    m, x, r = fixture(mode)
    m.eval()
    m.objective(x, r, beta=1.)['loss'].backward()
    absent = m.support == 0
    assert torch.count_nonzero(m.decoder_weight.grad.T[absent]) == 0
    if mode == 'masked':
        assert torch.count_nonzero(m.encoder_weight.grad[absent]) == 0
    else:
        assert torch.count_nonzero(m.encoder_weight.grad[absent]) > 0
    assert torch.count_nonzero(m.learned_weights()[absent]) == 0


def test_eval_is_deterministic_and_train_samples_latents():
    m, x, _ = fixture()
    m.eval()
    torch.testing.assert_close(m(x)[0], m(x)[0], rtol=0, atol=0)
    m.train()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        a, b = m(x)[0], m(x)[0]
    assert not torch.equal(a, b)


def test_matched_measured_scoring_uses_same_path_scale_and_freezes_parameters():
    m, x, r = fixture()
    ae = ReferenceAE(m.reference_prior)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    m.train()
    a = gene_residual_scores(m, r, x, variance=2.)
    b = gene_residual_scores(ae, r, x, variance=2.)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, (x-m.decode(r)).square().mean(0)/2)
    assert not a.requires_grad and m.training
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)


def test_reference_training_learns_noise_and_reproduces_without_rng_side_effects():
    m, x, r = fixture()
    n, _, _ = fixture()
    old_noise = m.log_observation_variance.detach().clone()
    rng = torch.random.get_rng_state().clone()
    m.eval(); n.eval()
    opts = dict(steps=5, learning_rate=.001, seed=41, beta_schedule=[0., .25, .5, .75, 1.])
    notifications = []
    history = fit_reference(m, x, r, progress=lambda step, terms: notifications.append(step), **opts)
    assert notifications == [1, 2, 3, 4, 5]
    assert not m.training and torch.equal(rng, torch.random.get_rng_state())
    assert not torch.equal(old_noise, m.log_observation_variance)
    fit_reference(n, x, r, **opts)
    assert len(history) == 5
    for a, b in zip(m.parameters(), n.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_ae_training_and_scoring_adapter_abstention_do_not_mutate_reference():
    m, x, r = fixture()
    ae = ReferenceAE(m.reference_prior)
    fit_reference(ae, x, r, steps=2, learning_rate=.001, seed=41, alignment_weight=1.)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    # Very high explicit threshold selects no target; exact original anchor remains.
    out = adapt_with_reference_scores(m, r, x, anchor_prior=m.reference_prior.numpy(),
        variance=m.observation_variance, z_threshold=100., strength_scale=.1,
        allow_new_edges=True)
    np.testing.assert_array_equal(out['weights'], m.reference_prior.numpy())
    assert not out['selected'].any()
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)


def test_invalid_variance_and_prior_conventions_are_rejected():
    m, x, r = fixture()
    with pytest.raises(ValueError):
        ReferenceVAE(m.reference_prior, prior_std=0., observation_std=1.)
    with pytest.raises(ValueError):
        gene_residual_scores(m, r, x, variance=torch.ones(2))
    with pytest.raises(ValueError):
        m.objective(x, r, beta=-1.)
    with pytest.raises(ValueError):
        fit_reference(m, x, r, steps=2, learning_rate=.01, seed=1, beta_schedule=[1.])


@pytest.mark.parametrize('allow', [False, True])
def test_active_score_adaptation_respects_edge_mode_without_changing_model(allow):
    m, x, r = fixture()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    prior = m.reference_prior.numpy().copy()
    result = adapt_with_reference_scores(m, r, x, anchor_prior=prior,
        variance=m.observation_variance, z_threshold=-100., strength_scale=.1,
        allow_new_edges=allow)
    assert result['selected'].all()
    assert not np.array_equal(result['weights'], prior)
    absent = prior == 0
    if allow:
        assert np.any(result['weights'][absent] != 0)
    else:
        np.testing.assert_array_equal(result['weights'][absent], prior[absent])
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)


def test_conditional_predictive_moments_include_latent_and_observation_variance():
    m, _, r = fixture()
    mean, variance = m.conditional_predictive_moments(r)
    weights = m.learned_weights()
    covariance = m.prior_variance*(weights@weights.T)+m.observation_variance*torch.eye(3,dtype=weights.dtype)
    distribution = torch.distributions.MultivariateNormal(r@weights.T,covariance_matrix=covariance)
    torch.testing.assert_close(mean,distribution.mean)
    torch.testing.assert_close(variance.expand_as(mean),distribution.variance)
    assert (variance > m.observation_variance).all()


def test_full_predictive_score_matches_marginal_distribution_and_freezes_reference():
    from smallregnet.reference_models import full_predictive_gene_scores
    m, x, r = fixture()
    before = {k:v.clone() for k,v in m.state_dict().items()}
    mean, variance = m.conditional_predictive_moments(r)
    expected = ((x-mean)**2).mean(0)/variance
    actual = full_predictive_gene_scores(m,r,x)
    torch.testing.assert_close(actual,expected)
    assert not actual.requires_grad
    # Targets enter residuals only: changing them cannot change prediction moments.
    mean2, variance2 = m.conditional_predictive_moments(r)
    torch.testing.assert_close(mean2,mean)
    torch.testing.assert_close(variance2,variance)
    for key,value in m.state_dict().items():
        torch.testing.assert_close(value,before[key],rtol=0,atol=0)


def test_matched_ae_vae_scoring_accepts_shared_predictive_variance_vector():
    m,x,r = fixture()
    ae = ReferenceAE(m.reference_prior)
    _,variance = m.conditional_predictive_moments(r)
    torch.testing.assert_close(gene_residual_scores(ae,r,x,variance=variance),
                               gene_residual_scores(m,r,x,variance=variance))
    with pytest.raises(ValueError):
        gene_residual_scores(m,r,x,variance=torch.ones((1,3)))


def test_adaptation_default_uses_full_predictive_variance():
    from smallregnet.reference_models import full_predictive_gene_scores
    m,x,r = fixture()
    result = adapt_with_reference_scores(m,r,x,anchor_prior=m.reference_prior.numpy(),
        z_threshold=100.,strength_scale=.1,allow_new_edges=True)
    np.testing.assert_allclose(result['scores'],full_predictive_gene_scores(m,r,x).numpy())
    np.testing.assert_array_equal(result['weights'],m.reference_prior.numpy())


def test_analytic_expected_elbo_includes_latent_variance_and_exact_kl():
    m,x,r = fixture()
    mean,logvar = m.encode(x)
    weights=m.learned_weights()
    expected_second_moment=(x-mean@weights.T).square()+logvar.exp()@weights.square().T
    expected_nll=.5*(expected_second_moment/m.observation_variance
                    +m.log_observation_variance+np.log(2*np.pi)).sum(1).mean()
    q=torch.distributions.Normal(mean,(.5*logvar).exp())
    p=torch.distributions.Normal(r,m.prior_variance.sqrt())
    kl=torch.distributions.kl_divergence(q,p).sum(1).mean()
    terms=m.expected_objective(x,r,beta=.4)
    torch.testing.assert_close(terms['loss'],expected_nll+.4*kl)
    plug_in=((x-mean@weights.T).square()).mean()
    assert m.expected_reconstruction_mse(x) > plug_in


def test_profiled_noise_is_stationary_and_improves_same_expected_objective():
    m,x,r=fixture()
    before=m.expected_objective(x,r,beta=1.)['loss'].detach()
    optimum=m.expected_reconstruction_mse(x).detach()
    m.profile_observation_variance(x)
    torch.testing.assert_close(m.observation_variance,optimum)
    after=m.expected_objective(x,r,beta=1.)['loss']
    assert after.detach() <= before
    after.backward()
    torch.testing.assert_close(m.log_observation_variance.grad,torch.zeros_like(m.log_observation_variance),atol=1e-12,rtol=0)


def test_analytic_profile_training_keeps_noise_at_exact_optimum_and_restores_flags():
    m,x,r=fixture();m.eval()
    rng=torch.random.get_rng_state().clone()
    fit_reference(m,x,r,steps=5,learning_rate=.001,seed=41,beta_schedule=[0.,.25,.5,.75,1.],
                  vae_estimator='analytic',noise_optimizer='profiled_mle')
    assert not m.training and m.log_observation_variance.requires_grad
    torch.testing.assert_close(m.observation_variance,m.expected_reconstruction_mse(x))
    assert torch.equal(rng,torch.random.get_rng_state())
