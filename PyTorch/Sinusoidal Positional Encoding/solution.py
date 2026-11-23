import math
import torch

def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    positions = torch.arange(0, seq_len)
    positions = positions.reshape(seq_len, 1)
    positions = positions.broadcast_to(seq_len, d_model)
    indexes = torch.arange(0, d_model//2)
    indexes = indexes.reshape(d_model//2,1).broadcast_to(d_model//2, 2).reshape(1, d_model).broadcast_to(seq_len, d_model)
    values = positions * torch.exp(torch.log(10000**((-2*indexes)/d_model)))

    trigs = torch.tensor([0, math.pi/2])
    trigs = trigs.broadcast_to(d_model//2, 2)

    trigs = trigs.reshape(1, d_model)
    trigs = trigs.broadcast_to(seq_len, d_model)
    values = values+trigs
    values = torch.sin(values)
    return values
