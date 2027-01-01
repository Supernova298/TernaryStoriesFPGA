import os, torch
from tern_rounding import ternarize
from activation_quantizer import integerize
class TernLinear(torch.nn.Linear):
        def forward(self, x):
                weight_ste = self.weight + (ternarize(self.weight)-self.weight).detach()
                input_ste = x + (integerize(x)-x).detach()
                return torch.nn.functional.linear(input_ste, weight_ste, self.bias) 
