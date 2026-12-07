import torch


def compute(alpha_belief, u_belief, alpha0, A):
    '''
    The bridge error: the one quantity in the whole two-tier model that is not internal
    to a single tier's own generative model. It compares what level 1 currently believes
    alpha is against what level 2's belief about u implies alpha should be, given the
    same alpha(t) = alpha0 + A*u(t) relationship used to build the ground truth in
    functions/lotka_oscillator.py:

        eps_bridge = alpha_belief - (alpha0 + A * u_belief)

    :param alpha_belief: current belief about alpha -- mu_x[2] of the level-1 gen_mu,
        i.e. the alpha slot of lv_with_latent_alpha's 3-dim state (prey, predator, alpha)
    :param u_belief: current belief about u -- mu_z[0] of the level-2 gen_mu, i.e. the u
        slot of oscillator's 2-dim state (u, v)
    :param alpha0: baseline growth rate, same constant used when building the true
        alpha(t) in functions/lotka_oscillator.py
    :param A: oscillation amplitude, same constant used in functions/lotka_oscillator.py
    :return: eps_bridge, a scalar (0-dim tensor) prediction error
    '''
    eps_bridge = alpha_belief - (alpha0 + A * u_belief)
    return eps_bridge