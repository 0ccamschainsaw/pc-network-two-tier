import torch


def pullback(x):
    L = len(x)

    A = 0.50*torch.eye(L)
    centre = torch.tensor([1.0, 1.0])

    output = torch.matmul(-A, (x - centre))
    return output

def trigonometric(x):
    '''
    Inputs:
    - x: the state vector
    Output:
    -f(x): Which is a trigonometric function
    '''
    l = []
    for idx in range(len(x)):
        l.append(torch.sin(x[idx]))
    output = torch.stack(l)
    return output

def lotka_volterra_true(x, alpha=0.7, beta=0.5, gamma=0.3, delta=0.2):
    prey, predator = x[0], x[1]
    dprey = alpha * prey - beta * prey * predator
    dpred = -gamma * predator + delta * prey * predator
    output = torch.stack([dprey, dpred])
    return output

def lotka_volterra_mismatched(x, alpha=0.9, beta=0.35, gamma=0.4, delta=0.15):
    return lotka_volterra_true(x, alpha, beta, gamma, delta)

def linear_flow(x, B=None):
    '''
    Generic linear flow f(x) = Bx, no attractor point.
    Default B is a pure rotation matrix (no fixed point pull, no decay).
    '''
    if B is None:
        B = torch.tensor([[0.0, -1.0],
                           [1.0,  0.0]])
    output = torch.matmul(B, x)
    return output


def pure_decay(x, rate=0.5, centre=None):
    '''
    Same family as `pullback` but with centre at the origin instead of (1,1) --
    isolates whether the attractor's LOCATION matters as much as its linearity.
    '''
    if centre is None:
        centre = torch.zeros(len(x))
    A = rate * torch.eye(len(x))
    output = torch.matmul(-A, (x - centre))
    return output


#week2 code, alpha is slow oscillator, which is not a fixed parameter anymore, but a latent state that the model has to infer
def lv_with_latent_alpha(x, v_belief, A=0.2, omega=0.0458,
                         beta=0.5, gamma=0.3, delta=0.2):

    prey, predator, alpha = x[0], x[1], x[2]
    dprey = alpha * prey - beta * prey * predator
    dpred = -gamma * predator + delta * prey * predator
    dalpha = -A * omega * v_belief
    output = torch.stack([dprey, dpred, dalpha])

    return output


def lv_driven_by_oscillator(x, u_belief, alpha0=0.7, A=0.2,
                             beta=0.5, gamma=0.3, delta=0.2):
    """Fast Lotka--Volterra flow with alpha deterministically supplied by level 2."""
    prey, predator = x[0], x[1]
    alpha = alpha0 + A * u_belief
    dprey = alpha * prey - beta * prey * predator
    dpred = -gamma * predator + delta * prey * predator
    return torch.stack([dprey, dpred])


def oscillator(z, omega=0.0458, kappa=0):
    u, v = z[0], z[1]
    r2 = u**2 + v**2
    du = -omega*v + kappa*u*(1 - r2)
    dv =  omega*u + kappa*v*(1 - r2)
    return torch.stack([du, dv])
