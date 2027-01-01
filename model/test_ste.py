import torch
from tern_linear import TernLinear

linLayer = TernLinear(64,64,False) # make random weight matrix
x = torch.randn(64, requires_grad=True) # random activation tensor
output = linLayer(x) # do a forward pass
loss = output.square().mean() # simple fake loss for the backwards to link contriburion
loss.backward() # do the backward pass
print("These need to be finite and have nonzero values")
print("Weight gradients:", linLayer.weight.grad)
print("Activation gradients", x.grad)


