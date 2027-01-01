import argparse
import math
import os
import sys
import time
import torch

p = argparse.ArgumentParser()
p.add_argument("--llama2c", default="~/Repo/llama2.c", help="path to the llama2.c clone")
p.add_argument("--ckpt", default=None, help="checkpoint (default: <llama2c>/stories260K/stories260K.pt)")
p.add_argument("--batch_size", type=int, default=128)
p.add_argument("--iters", type=int, default=100, help="number of val batches (Karpathy: 100)")
p.add_argument("--device", default="auto", help="auto | mps | cpu")
p.add_argument("--seed", type=int, default=1337)
activation_limit = p.add_mutually_exclusive_group() # both of the following quant activations, so only one can be true
activation_limit.add_argument("--quantize_activations", action = "store_true", help = "T/F quantizing the activations from floats to int8s")
activation_limit.add_argument("--ste", action = "store_true", help = "use STE quantizing so we can train")
args = p.parse_args()

#     Needs absolute paths, because python is really semantic about it and also I was just having issues
llama2c = os.path.abspath(os.path.expanduser(args.llama2c))
ckpt_path = os.path.abspath(os.path.expanduser(
    args.ckpt or os.path.join(llama2c, "stories260K", "stories260K.pt")))
assert os.path.isfile(os.path.join(llama2c, "model.py")), f"no model.py in {llama2c}"
assert os.path.isfile(ckpt_path), f"checkpoint not found: {ckpt_path}"


# force python to regognize the other folder. 
sys.path.insert(0, llama2c)
from model import ModelArgs, Transformer  # llama2.c/model.py
from tinystories import Task              # llama2.c/tinystories.py
from activation_quantizer import integerize as integerize, setup as act_quant # my function, model/activation_quantizer.py
from tern_linear import setup_ste as gradient_protect
# tinystories.py looks for data/ relative to the current directory.
os.chdir(llama2c)

if args.device == "auto":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
else:
    device = args.device
torch.manual_seed(args.seed)

# grab the model checkpoint data
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = Transformer(ModelArgs(**ckpt["model_args"]))
state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
model.load_state_dict(state)  # strict: errors if any name doesn't match
if (args.quantize_activations):
        act_quant(model) # prime the needed matrices with the forward pre-hook integerization
elif (args.ste):
        gradient_protect(model) # intead, use .detach to make the gradients work better in back prop (also does above)
model.to(device).float().eval()  # float32; eval() turns dropout off
# Average the loss over a fixed number of val batches.
# The val stream's order is fixed by tinystories.py (rng seed 42), so the
# same --batch_size/--iters always sees the same tokens.
batches = Task.iter_batches(
    batch_size=args.batch_size, device=device, num_workers=0,
    split="val", max_seq_len=ckpt["model_args"]["max_seq_len"],
    vocab_size=ckpt["model_args"]["vocab_size"], vocab_source="custom",
)
losses = []
t0 = time.time()
with torch.no_grad():
    for _ in range(args.iters):
        X, Y = next(batches)
        model(X, Y)
        losses.append(model.last_loss.item())

n = len(losses)
mean = sum(losses) / n
std = math.sqrt(sum((x - mean) ** 2 for x in losses) / (n - 1)) if n > 1 else 0.0
tokens = n * args.batch_size * ckpt["model_args"]["max_seq_len"]

print(f"checkpoint   {ckpt_path}")
print(f"device       {device}, float32, seed {args.seed}")
print(f"batches      {n} x {args.batch_size} x {ckpt['model_args']['max_seq_len']} = {tokens:,} tokens")
print(f"val loss     {mean:.4f}  (std err {std / math.sqrt(n):.4f})")
print(f"perplexity   {math.exp(mean):.3f}")
if "best_val_loss" in ckpt:
    print(f"reported     {float(ckpt['best_val_loss']):.4f}  (best_val_loss stored in checkpoint)")
print(f"time         {time.time() - t0:.1f} s")
