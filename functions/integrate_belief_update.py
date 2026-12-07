import torch
torch.set_default_dtype(torch.float64)

def integrate_belief_update(func, y0_flat, args, dt, num_steps):
    """
    Fixed-step Euler integration of the belief-update ODE, replacing solve_ivp.
    Matches the original design intent (num_steps gradient-ascent micro-steps of
    size state_lr = dt/num_steps) instead of adaptively integrating what is really
    a fixed small-step relaxation process. Avoids the Jacobian-conditioning failures
    that alpha_rate_gain's cross-dimension scaling causes in implicit solvers, and
    decouples the real observation interval dt from the number/size of micro-steps.
    """
    h = dt / num_steps
    y = torch.from_numpy(y0_flat).clone()
    for _ in range(num_steps):
        dydt = func(0, y.numpy(), *args)          # gradient.compute_two_tier returns a torch tensor
        if not torch.is_tensor(dydt):
            dydt = torch.as_tensor(dydt)
        y = y + h * dydt
    return y.numpy()