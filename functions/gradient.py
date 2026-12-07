import torch
from functions import compute_e_y, compute_e_x, compute_vfe
def compute(t, gen_mu, gen_y, f, g, D, gen_pi_x, gen_pi_y, kx, ky, dx, dy):
    # Convert NumPy array to a PyTorch tensor
    gen_mu = torch.from_numpy(gen_mu).reshape((kx,dx))
    # Set requires_grad=True
    gen_mu.requires_grad_(True)
    # compute the error terms using the best solution gen_mu
    gen_e_y, gen_y_hat = compute_e_y.compute(gen_mu, gen_y, g, ky)
    gen_e_x = compute_e_x.compute(gen_mu, f, kx, dx)
    # Calculate the vfe
    vfe = compute_vfe.compute(kx, dx, ky, dy, gen_e_y, gen_pi_y, gen_e_x, gen_pi_x)
    # Compute negative gradients with respect to gen_mu
    negative_grad_vfe = - torch.autograd.grad(outputs=vfe, inputs=gen_mu)[0]
    with torch.no_grad():
        result = torch.matmul(D, gen_mu.data.reshape(kx * dx)).reshape((kx, dx)) + negative_grad_vfe
    return result.reshape((kx*dx))


def compute_two_tier(t, gen_mu_flat, gen_y1, f1, g1, D_joint, gen_pi_x1, gen_pi_y1, kx1, ky1, dx1, dy1,
                      f2, gen_pi_x2, kx2, dx2, alpha0, A, omega):
    '''Coupled update for a fast LV state and a slow oscillator state.

    Alpha is calculated inside ``f1`` from ``mu2[0, 0]``.  Consequently no
    independent alpha coordinate or bridge penalty is present in this objective.
    Gradients from the observed LV trajectory still reach the oscillator through
    the LV dynamic prediction error.
    '''
    n1 = kx1 * dx1
    n2 = kx2 * dx2

    gen_mu_flat_t = torch.from_numpy(gen_mu_flat)
    gen_mu1 = gen_mu_flat_t[:n1].reshape((kx1, dx1)).clone().requires_grad_(True)
    gen_mu2 = gen_mu_flat_t[n1:].reshape((kx2, dx2)).clone().requires_grad_(True)

    # --- level 1 (fast, observed) ---
    gen_e_y1, gen_y1_hat = compute_e_y.compute(gen_mu1, gen_y1, g1, ky1)

    u_belief = gen_mu2[0][0]
    f1_bound = lambda mu_x: f1(mu_x, u_belief, alpha0=alpha0, A=A)
    gen_e_x1 = compute_e_x.compute(gen_mu1, f1_bound, kx1, dx1)

    # --- level 2 (slow, unobserved) ---
    gen_e_x2 = compute_e_x.compute(gen_mu2, f2, kx2, dx2)

    vfe1 = compute_vfe.compute(kx1, dx1, ky1, dy1, gen_e_y1, gen_pi_y1, gen_e_x1, gen_pi_x1)

    e_x2_flat = gen_e_x2.reshape(n2)
    vfe2 = 0.50 * torch.matmul(torch.matmul(e_x2_flat.T, gen_pi_x2), e_x2_flat)

    vfe_total = vfe1 + vfe2

    neg_grad1, neg_grad2 = torch.autograd.grad(outputs=vfe_total, inputs=[gen_mu1, gen_mu2])
    neg_grad1 = -neg_grad1
    neg_grad2 = -neg_grad2

    with torch.no_grad():
        mu_flat = torch.cat([gen_mu1.data.reshape(n1), gen_mu2.data.reshape(n2)])
        grad_flat = torch.cat([neg_grad1.reshape(n1), neg_grad2.reshape(n2)])
        result = torch.matmul(D_joint, mu_flat) + grad_flat

    return result.reshape(-1)
