'''
main_two_tier.py -- runs the two-tier (LV+latent-alpha / oscillator) belief-update loop
end to end, on top of the machinery added across week2_plan.md's steps:
    functions/lotka_week2.py        (ground truth: LV process with oscillator-driven alpha)
    dynamics.lv_driven_by_oscillator (level-1 flow)
    dynamics.oscillator             (level-2 flow)
    compute_vfe.compute
    compute_D.compute_joint         (block-diagonal D across both tiers)
    gradient.compute_two_tier       (the coupled belief-update ODE)

This intentionally does NOT go through initialise.set()/parameters.yaml: that config
path assumes a single (kx, ky, f, g) tuple and a single dynamics function, neither of
which holds for the two-tier model. Restructuring
parameters.yaml for the two-tier case is exactly the "main.py refactor to handle
asymmetric state dimensions across tiers" flagged as future work -- this script hardcodes
its config instead, as the simplest way to actually exercise the new machinery now.
'''
import os
from datetime import datetime

from tqdm import tqdm

import matplotlib.pyplot as plt

import torch
torch.set_default_dtype(torch.float64)

from functions import (seed, add_noise, compute_D, compute_autocov, gradient,
                        update_gen_y, dynamics, likelihood, lotka_week2,
                        integrate_belief_update)

seed.generate()

# ---------------------------------------------------------------------------
# Shape parameters for each tier.
#   Level 1 (fast, observed):  x = (prey, predator)             -> kx1=2, dx1=2
#                               y = (prey, predator)             -> ky1=1, dy1=2
#   Level 2 (slow, unobserved): z = (u, v)                       -> kx2=2, dx2=2
# Level 2 has no direct observations. Its state affects level 1 through
# alpha = alpha0 + A*u, evaluated inside the level-1 flow.
# ---------------------------------------------------------------------------
kx1, dx1 = 2, 2
ky1, dy1 = 1, 2
kx2, dx2 = 2, 2

# ---------------------------------------------------------------------------
# Generative process: build ground truth via the two-tier LV + oscillator system.
# alpha0/A/omega must match the inference model below.
# ---------------------------------------------------------------------------
# omega is deliberately sqrt(alpha0*gamma)/10 -- the LV system linearized about its
# interior fixed point oscillates at sqrt(alpha0*gamma) ~= 0.458 rad/time with these
# alpha0/gamma, so the level-2 oscillator here runs genuinely ~10x slower, per the
# explicit timescale-separation requirement (an earlier default of omega=0.5 was
# almost the SAME rate as the LV system's own oscillation -- caught and fixed).
# T is set to ~3 oscillator periods (2*pi/omega ~ 137 each) so the slow modulation is
# actually visible in the run, not just a small fraction of one cycle.
#dt for simulations
dt_sim = 0.02
# Time between observations / inference updates
observation_dt = 0.2
alpha0, beta, gamma_lv, A, omega = 0.7, 0.5, 0.3, 0.01, 0.0458
T = float(2 * (2 * torch.pi / omega))
x_true, alpha_true, u_true, v_true = lotka_week2.build(
    dt_sim, T, alpha0=alpha0, A=A, omega=omega, beta=beta, gamma=gamma_lv
)
sample_every = int(round(observation_dt / dt_sim))

x_obs = x_true[::sample_every]
alpha_obs = alpha_true[::sample_every]
u_obs = u_true[::sample_every]
v_obs = v_true[::sample_every]

# Only prey/predator are ever observed -- alpha is latent, sensed only indirectly
# through its effect on the LV trajectory itself.
y1 = add_noise.add(x_obs, mu=0.0, sigma=0.2, noise_type='white')

# ---------------------------------------------------------------------------
# Precisions. Kept simple/fixed for this first pass -- same pattern main.py uses
# (Gaussian-kernel autocovariance for the generalized-coordinate correlation, identity
# for the per-dimension precision), just built separately for each tier.
# ---------------------------------------------------------------------------
lambda_value = torch.tensor(4.0)
h_value = torch.tensor(0.0, requires_grad=True)

s_y1 = torch.inverse(compute_autocov.compute(ky1, h_value, lambda_value))
s_x1 = torch.inverse(compute_autocov.compute(kx1, h_value, lambda_value))
s_x2 = torch.inverse(compute_autocov.compute(kx2, h_value, lambda_value))

#precision matrices for the observation and state noise, for each tier
p_y1 = torch.diag(torch.tensor([0.10, 0.10]))
p_x2 = torch.diag(torch.tensor([0.1, 1.0]))
p_x1 = torch.diag(torch.tensor([1.0, 2.0]))

gen_pi_y1 = torch.kron(s_y1, torch.inverse(p_y1))
gen_pi_x1 = torch.kron(s_x1, torch.inverse(p_x1))
gen_pi_x2 = torch.kron(s_x2, torch.inverse(p_x2))

# Block-diagonal shift matrix spanning both tiers.
D_joint = compute_D.compute_joint(kx1, dx1, kx2, dx2)

# ---------------------------------------------------------------------------
# Initial beliefs and functions for each tier.
# ---------------------------------------------------------------------------
gen_mu1 = torch.zeros(kx1, dx1)
gen_mu2 = torch.zeros(kx2, dx2)

gen_mu1[0] = torch.tensor([1.0, 0.5])

# true LV derivatives at t=0
gen_mu1[1] = torch.tensor([
    (alpha0 + A) * 1.0 - 0.5 * 1.0 * 0.5,
    -0.3 * 0.5 + 0.2 * 1.0 * 0.5,
])

# u=cos(0), v=sin(0)
gen_mu2[0] = torch.tensor([1.0, 0.0])

# u_dot=0, v_dot=omega
gen_mu2[1] = torch.tensor([0.0, omega])
gen_y1 = torch.stack([torch.zeros(dy1) for _ in range(ky1)])

f1, g1 = dynamics.lv_driven_by_oscillator, likelihood.project_observed
f2 = dynamics.oscillator

num_steps = 50

# ---------------------------------------------------------------------------
# Inference loop: at each observation, integrate the coupled belief-update ODE
# (gradient.compute_two_tier) forward, exactly like main.py's single-tier loop does
# with gradient.compute -- just with both tiers' beliefs packed into one flat vector.
# ---------------------------------------------------------------------------
n1, n2 = kx1 * dx1, kx2 * dx2
alpha_estimates, u_estimates = [], []
x1_estimates, x2_estimates = [], []

for i, obs in enumerate(tqdm(y1)):
    gen_y1 = update_gen_y.update(obs, gen_y1, observation_dt)

    gen_mu_flat0 = torch.cat([gen_mu1.ravel(), gen_mu2.ravel()]).detach().numpy()

    args = (gen_y1, f1, g1, D_joint, gen_pi_x1, gen_pi_y1, kx1, ky1, dx1, dy1,
            f2, gen_pi_x2, kx2, dx2, alpha0, A, omega)
    final_flat = torch.from_numpy(integrate_belief_update.integrate_belief_update(
        gradient.compute_two_tier, gen_mu_flat0, args, observation_dt, num_steps
    ))
    gen_mu1 = final_flat[:n1].reshape((kx1, dx1))
    gen_mu2 = final_flat[n1:].reshape((kx2, dx2))

    alpha_estimates.append((alpha0 + A * gen_mu2[0, 0]).item())
    u_estimates.append(gen_mu2[0, 0].item())
    x1_estimates.append(gen_mu1[0, 0].item())
    x2_estimates.append(gen_mu1[0, 1].item())

    if i % 20 == 0:
        print('step %d: alpha_belief=%.3f (true=%.3f), u_belief=%.3f (true=%.3f)'
              % (i, alpha_estimates[-1], alpha_obs[i].item(),
                 gen_mu2[0, 0].item(), u_obs[i].item()))

# ---------------------------------------------------------------------------
# A quick plot comparing inferred states with ground truth.
# ---------------------------------------------------------------------------
os.makedirs('results', exist_ok=True)
fig, axes = plt.subplots(4, 1, figsize=(10, 14))
axes[0].plot(alpha_obs.numpy(), label='true alpha(t)')
axes[0].plot(alpha_estimates, label='believed alpha')
axes[0].legend(); axes[0].set_title('Level-1 alpha: belief vs. ground truth')

axes[1].plot(u_obs.numpy(), label='true u(t)')
axes[1].plot(u_estimates, label='believed u')
axes[1].legend(); axes[1].set_title('Level-2 u: belief vs. ground truth')

axes[2].plot(x_obs[:, 0].numpy(), label='true x1 (prey)')
axes[2].plot(x1_estimates, label='believed x1 (prey)')
axes[2].legend(); axes[2].set_title('Level-1 x1: belief vs. ground truth')

axes[3].plot(x_obs[:, 1].numpy(), label='true x2 (predator)')
axes[3].plot(x2_estimates, label='believed x2 (predator)')
axes[3].legend(); axes[3].set_title('Level-1 x2: belief vs. ground truth')

fig.tight_layout()
out_path = os.path.join('results', 'two_tier_run_%s.png' % datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
fig.savefig(out_path)
predator_rmse = torch.sqrt(torch.mean((torch.tensor(x2_estimates) - x_obs[:, 1]) ** 2))
print('Predator x2 RMSE: %.4f' % predator_rmse.item())
print('Saved plot to', out_path)
