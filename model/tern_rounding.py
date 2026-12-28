import os, torch

path = os.path.expanduser("~/Repo/llama2.c/stories260k/stories260k.pt")
check = torch.load(path, map_location = "cpu")

#print(check["model"])
matrices = check["model"]
count = 0
macs = 0
zeroes = 0
for name, matrix in list(matrices.items()):
	newname = name.removeprefix("_orig_mod.")
	if "layers." in name and "norm" not in name:
		W = matrices.pop(name) # remove old matrix
		y = W.abs().mean(1, True).clamp(min=1e-5) # the absolute mean of the rows, clamped
		codes = (W/y).round().clamp(-1,1) # normalize by the average, then filter them into -1, 0, or 1	
		macs = macs + torch.count_nonzero(codes).item() # add elements
		zeroes = zeroes + (codes == 0).sum().item() # grab the zeroes
		assert torch.isin(codes, torch.tensor([-1., 0., 1.])).all(), "Ternary rounding failed" # checking tern
		# notice the * y, this is just for now
		W2 = codes * y
		matrices[newname] = W2 # replace with stripped name and ternary matrix
		count = count + 1
	else:
		matrices[newname] = matrices.pop(name)
assert count == 35, "INCORRECT NUMBER OF MATRICES MODIFIED!!!!!"
print(macs+zeroes)
assert macs+zeroes == 226560, "Incorrect number of operations done"
print(zeroes / (macs+zeroes))
#print(check["model"])
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = os.path.join(repo, "checkpoints")
dest = os.path.join(folder, "stories260k_ternary.pt")
os.makedirs(folder, exist_ok = True) # making/remaking the path
torch.save(check, dest) # I need to learn directory management
