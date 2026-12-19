# this is to basically just print out config data and matrix shapes
import os, torch

path = os.path.expanduser("~/Repo/llama2.c/stories260K/stories260K.pt") # make sure to change the name of Repo
ckpt = torch.load(path, map_location="cpu")   # loads the dict; "cpu" = don't look for a GPU because that's the point

print(ckpt["model_args"])                     # the config: dim, n_layers, hidden_dim...

total = 0
for name, t in ckpt["model"].items():         # "model" = every weight, by name
    name = name.removeprefix("_orig_mod.")
    print(f"{name:45s} {tuple(t.shape)}")
    total += t.numel()                        # numel = number of values in that tensor
print("total:", total)

