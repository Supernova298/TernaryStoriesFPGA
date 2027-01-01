import os, torch
from tern_rounding import ternarize
from activation_quantizer import integerize
class TernLinear(torch.nn.Linear):
        def forward(self, x):
                weight_ste = self.weight + (ternarize(self.weight)-self.weight).detach()
                input_ste = x + (integerize(x)-x).detach()
                return torch.nn.functional.linear(input_ste, weight_ste, self.bias) 
def setup_ste(model):
	count = 0
	for name, module in list(model.named_modules()):
		if isinstance(module, torch.nn.Linear) and "layers." in name:
			new = TernLinear(module.in_features, module.out_features, module.bias is not None) # same shape
			new.load_state_dict(module.state_dict()) # copy all of the data over, but with new forward
			model.set_submodule(name, new, True) # strict is true, breaks if the name is wrong somehow
			count = count + 1
	assert count == 35
