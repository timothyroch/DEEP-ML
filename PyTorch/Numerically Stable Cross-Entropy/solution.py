import torch

def cross_entropy(logits, targets):
    log_sum = torch.logsumexp(logits, dim=1)
    indices_preds = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    return (log_sum-indices_preds).mean()
