import os, torch

path = os.path.expanduser("~/Repo/llama2.c/stories260k/stories260k.pt")
check = torch.load(path, map_location = "cpu")

#print(check["model"])
matrices = check["model"]
for name, matrix in list(matrices.items()):
	newname = name.removeprefix("_orig_mod.")
	if "layers." in name and "norm" not in name:
		W = matrices.pop(name) # remove old matrix
		y = W.abs().mean(1, True).clamp(min=1e-5) # the absolute mean of the rows, clamped
		W2 = (W/y).round().clamp(-1,1) * y # normalize by the average, then filter them into -1, 0, or 1	
		# notice the *s, this is just for now
		matrices[newname] = W2 # replace with stripped name and ternary matrix
	else:
		matrices[newname] = matrices.pop(name)
print(check["model"])
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dest = os.path.join(repo, "checkpoints", "stories260k_ternary.pt")
torch.save(check, dest) # I need to learn directory management
