import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    
    means = torch.mean(x, dim=-1).view(*(d for d in x.shape[:-1]), 1).broadcast_to(x.shape)
    vars = torch.var(x, dim=-1, correction=0).view(*(d for d in x.shape[:-1]), 1).broadcast_to(x.shape)

    gamma = gamma.reshape(*([1]*(len(x.shape)-1)), x.shape[-1])
    beta = beta.reshape(*([1]*(len(x.shape)-1)), x.shape[-1])

    den = torch.sqrt(vars+eps)
    y = gamma*((x-means)/den)+beta

    return y
