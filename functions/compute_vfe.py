import torch
def compute(kx, dx, ky, dy, gen_e_y, gen_pi_y, gen_e_x, gen_pi_x, gen_e_bridge=None, gen_pi_bridge=None):
    '''
    :param kx: The number of genenralised coordinates in x
    :param dx: The number of dimensions in x
    :param ky: The number of genenralised coordinates in y
    :param dy: The number of dimensions in y
    :param gen_e_y: The calculated generalised error gen_e_y (ky*dy) in observations
    :param gen_pi_y: The generalised precision of observations (ky*dy * ky*dy)
    :param gen_e_x: The generalised error in hidden state (kx*dx)
    :param gen_pi_x: The generalised precision of hidden states (kx*dx * kx*dx)
    :param gen_e_bridge: Optional. The bridge error (see compute_e_bridge.py) coupling
        two tiers together. None (the default) reproduces the original single-tier VFE
        exactly, so existing callers (main.py, gradient.py) do not need to change until
        they are actually updated to pass a bridge term through.
    :param gen_pi_bridge: Optional. The precision (scalar or matrix, matching the shape
        of gen_e_bridge flattened) weighting the bridge error. Required if
        gen_e_bridge is given.
    :return: The variational free energy (a scalar)
    '''

    # compute the quadratic terms in vfe
    quad_y = torch.matmul(torch.matmul(gen_e_y.reshape(ky*dy).T, gen_pi_y),gen_e_y.reshape(ky*dy))
    quad_x = torch.matmul(torch.matmul(gen_e_x.reshape(kx*dx).T, gen_pi_x),gen_e_x.reshape(kx*dx))

    # compute the final vfe
    vfe = 0.50*(quad_y + quad_x)

    # optionally fold in the bridge term coupling the two tiers together
    if gen_e_bridge is not None:
        e_bridge_flat = gen_e_bridge.reshape(-1)
        if gen_pi_bridge.ndim == 0:
            quad_bridge = gen_pi_bridge * torch.sum(e_bridge_flat ** 2)
        else:
            quad_bridge = torch.matmul(torch.matmul(e_bridge_flat.T, gen_pi_bridge), e_bridge_flat)
        vfe = vfe + 0.50*quad_bridge

    return vfe