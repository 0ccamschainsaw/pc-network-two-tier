import torch

def compute(kx,dx):
    '''
    :param kx: Number of generalised coordinates in x
    :param dx: Dimension of x
    :return: D torch tensor of shape (kx*dx * kx*dx)
    '''

    D = [torch.zeros((dx,dx))]*(kx*kx)
    D[1] = torch.eye(dx)
    i=1
    while(True):
        i += kx+1
        try:
            D[i] = torch.eye(dx)
        except:
            break
    D = torch.stack(D)
    temp = []
    i=0
    while(i<kx*kx):
        for j in range(dx):
            temp.append(D[i:i+kx][:,j].flatten())
        i += kx
    D = torch.stack(temp)
    return D


def compute_joint(kx1, dx1, kx2, dx2):
    '''
    Block-diagonal D spanning both tiers of the two-tier model:

        D_joint = blockdiag(D_level1, D_level2)

    D_level1 is the ordinary shift matrix (see compute() above) sized for level 1's own
    (kx1, dx1) -- e.g. (kx1=2, dx1=3) for lv_with_latent_alpha's (prey, predator, alpha)
    state. D_level2 is the same, sized for level 2's own (kx2, dx2) -- e.g. (kx2=2, dx2=2)
    for oscillator's (u, v) state.

    Per week2_plan.md, the two tiers only interact through the gradient term in
    gradient.py (the bridge error), NOT through D itself: D_joint has zero cross-tier
    entries by construction (torch.block_diag never mixes the two blocks), so on its own
    it just says "each tier's generalized-coordinate shift structure evolves
    independently" -- the actual coupling is layered on top of this in gradient.py.

    :param kx1, dx1: generalized coordinates / dimension for tier 1 (level 1)
    :param kx2, dx2: generalized coordinates / dimension for tier 2 (level 2)
    :return: D_joint, shape (kx1*dx1 + kx2*dx2, kx1*dx1 + kx2*dx2)
    '''
    D1 = compute(kx1, dx1)
    D2 = compute(kx2, dx2)
    D_joint = torch.block_diag(D1, D2)
    return D_joint