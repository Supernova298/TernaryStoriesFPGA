import torch
def integerize(inputTensor):
	y = 127 / inputTensor.abs().max(-1, True).values.clamp(min=1e-5) # scaling factor to int8
	codes = (inputTensor * y).round().clamp(-128,127) # actual int8 values
	return codes / y
def hook(module, args):
	return integerize(args[0])
def setup(model):
	count = 0
	for name, module in model.named_modules():
		if isinstance(module, torch.nn.Linear) and "layers." in name:
			module.register_forward_pre_hook(hook)
			count = count + 1
	assert count == 35
