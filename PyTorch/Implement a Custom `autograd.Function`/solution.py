import torch

class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        act = torch.relu(x)
        ctx.save_for_backward(act)
        return act

    @staticmethod
    def backward(ctx, grad_output):
        act = ctx.saved_tensors[0]
        act = torch.where(act>0, 1, 0)
        return act*grad_output
