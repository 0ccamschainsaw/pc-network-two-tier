def project_observed(x):
    '''Return the observed prey and predator components of the level-1 state.'''
    return x[:2]


def identity(x):
    '''
    Input:
    - hidden state vector x
    Output:
    - The output vector: g(x)
    '''
    output = x
    return output