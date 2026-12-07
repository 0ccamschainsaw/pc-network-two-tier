import torch

from functions import add_noise


def build(dt, T, alpha0=0.7, A=0.2, omega=0.0458, beta=0.5, gamma=0.3, delta=0.2):
    '''
    Two-tier generative process: a Lotka-Volterra (prey, predator) pair whose growth
    rate alpha is itself time-varying, driven by a slow harmonic oscillator instead of
    being a fixed constant (as it is in lotka.py):

        alpha(t) = alpha0 + A * cos(omega * t)

    The oscillator itself is the unit-circle system (u, v) = (cos(omega t), sin(omega t)),
    which is the "level-2" latent that the two-tier model will have to infer purely from
    its effect on alpha (and hence on the observed prey/predator trajectory) -- (u, v) is
    never observed directly.

    TIMESCALE: the default omega=0.0458 is deliberately chosen to make the oscillator
    run ~10x SLOWER than the LV system's own natural oscillation, not an arbitrary
    value. The LV system linearized about its interior fixed point oscillates at
    omega_LV = sqrt(alpha0*gamma) (the standard textbook result for Lotka-Volterra);
    with the defaults below that's sqrt(0.7*0.3) ~= 0.458 rad/time (period ~13.7). One
    tenth of that frequency is ~0.0458 rad/time (period ~137). If alpha0/gamma are
    changed, omega should be recomputed as sqrt(alpha0*gamma)/10 to preserve the
    intended timescale separation -- this is exactly what "level 2 is slow relative to
    level 1" is supposed to mean, and getting this ratio close to 1 (as an earlier,
    unchecked default of 0.5 did) collapses the two-level structure into two
    indistinguishable-rate systems.

    :param dt: time step used to integrate the ODEs (Euler, matching lotka.py's scheme)
    :param T: total integration time; N = T/dt steps are taken. Should span several
        oscillator periods (2*pi/omega) to actually see the slow modulation -- with the
        default omega, that means T on the order of a few hundred, not a few tens.
    :param alpha0: baseline prey growth rate (centre value of alpha's oscillation)
    :param A: amplitude of the oscillatory modulation of alpha
    :param omega: angular frequency of the oscillator driving alpha
    :param beta, gamma, delta: remaining Lotka-Volterra rate constants, same roles as in
        lotka.py's build()
    :return:
        x: (N, 2) tensor of true (prey, predator) trajectories -- the only thing
            lotka.py's build() used to return
        alpha_true: (N,) tensor, the true alpha(t) actually used to drive x at each step
        u_true, v_true: (N,) tensors, the true oscillator state (cos(omega t), sin(omega t))
            -- ground truth for the level-2 latent, used only for validating inference,
            never fed into the integration of x itself
    '''
    N = int(T / dt)

    # Ground-truth oscillator and alpha(t), computed once up front since they don't
    # depend on the LV state -- alpha(t) modulates x, not the other way around.
    # We add the same kind of independent Gaussian noise to the latent oscillator state
    # as is added to the observed LV state, so u and v are noisy latent variables rather
    # than perfectly clean hidden coordinates.
    t = torch.arange(N, dtype=torch.get_default_dtype()) * dt
    u_true = torch.cos(omega * t)
    v_true = torch.sin(omega * t)
    uv_noisy = add_noise.add(torch.stack([u_true, v_true], dim=1),
                            mu=0.0, sigma=0.1, noise_type='white')
    u_true, v_true = uv_noisy[:, 0], uv_noisy[:, 1]
    alpha_true = alpha0 + A * u_true

    # Assign the initial value (same initial condition as lotka.py)
    x_1 = torch.zeros(N)
    x_2 = torch.zeros(N)
    x_1[0], x_2[0] = 1.0, 0.5

    x = [torch.tensor([x_1[0], x_2[0]])]
    for i in range(1, N):
        # alpha at the previous step drives this Euler update, exactly like a and the
        # other rate constants do in lotka.py -- the only change is that alpha is now
        # alpha_true[i-1] instead of a fixed scalar.
        a_prev = alpha_true[i - 1]
        x_1[i] = x_1[i - 1] + (a_prev * x_1[i - 1] - beta * x_1[i - 1] * x_2[i - 1]) * dt
        x_2[i] = x_2[i - 1] + (-gamma * x_2[i - 1] + delta * x_1[i - 1] * x_2[i - 1]) * dt
        x.append(torch.tensor([x_1[i], x_2[i]]))
    x = torch.stack(x)

    return x, alpha_true, u_true, v_true