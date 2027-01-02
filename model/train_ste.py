import torch, os, sys, time
from tern_linear import TernLinear, setup_ste

LLAMA2C = os.path.expanduser("~/Repo/llama2.c")
sys.path.insert(0, LLAMA2C)

from model import ModelArgs, Transformer
from tinystories import Task
ckpt_path = os.path.join(LLAMA2C, "stories260k", "stories260k.pt")
os.chdir(LLAMA2C)
#parameters
max_iters = 100
eval_interval = 25 # check every _ iterations
eval_size = 5 # how many validations to average together
best_loss = float("inf") # best validation loss seen thusfar in the program

# grab the model checkpoint data
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = Transformer(ModelArgs(**ckpt["model_args"]))
state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
model.load_state_dict(state)  # strict: errors if any name doesn't match
setup_ste(model) # use STE to keep the gradients but also run the model in ternary/int8 when forward
model.to("mps") # put it on the GPU

train_iter = Task.iter_batches(
  split="train",
  batch_size=128,
  max_seq_len=512,
  vocab_size=512,
  vocab_source="custom",
  device="mps"
)
val_iter = Task.iter_batches(
  split="val",
  batch_size=128,
  max_seq_len=512,
  vocab_size=512,
  vocab_source="custom",
  device="mps"
)
optimizer = model.configure_optimizers(
  weight_decay=0.05,
  learning_rate=1e-4,
  betas=(0.9, 0.99),
  device_type="mps"
) # actually chhanging the weights
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = os.path.join(repo, "checkpoints") # checkpoint storage destination (not kept in github)
os.makedirs(folder, exist_ok = True) # make sure save destination exists
t0 = time.time() # annnnd start
iterations = 1 # for readability
model.train() 
print("Iter   Loss   Grad norm   Time")
while iterations <= max_iters:
  rate = 0.0001 # get the learning rate for this iteration (bitLinear?)
  optimizer.zero_grad() # reset gradients
  X,Y = next(train_iter) # get a batch
  logits = model(X,Y) # do a pass through the model
  loss = model.last_loss # and get the loss of that pass
  loss.backward() # do the backwards pass to calculate gradients
  gradients = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # clipping, and getting the gradients for data display
  optimizer.step() # update weights
  # start the display stuff
  t1 = time.time()
  dt = t1 - t0
  t0 = t1
  print(f"{iterations}   {loss.item():.4f}   {gradients.item():.4f}   {dt*1000:.2f}ms")
  
  if (iterations) % eval_interval == 0: # every interval iterations, evaluate. say that 5 times fast
    model.eval()
    with torch.no_grad(): # dont use this for the gradients
      eval_losses = 0
      for _ in range(eval_size): # average of multiple batches
        X,Y = next(val_iter)
        model(X,Y)
        eval_losses += model.last_loss.item()
      avg_eval_losses = eval_losses / eval_size
      print(f"Step {iterations} Eval, Average Validation loss: {avg_eval_losses:.4f} Previous Best: {best_loss:.4f}") # get average loss for validation
      ckpt["model"] = model.state_dict()
      ckpt["optimizer"] = optimizer.state_dict()
      ckpt["it_num"] = iterations
      ckpt["val_loss"] = avg_eval_losses
      ckpt["best_val_loss"] = best_loss
      latest = os.path.join(folder, "storiesFPGA_training_latest.pt") # saving the latest trained checkpoint thus far in case it crashes
      torch.save(ckpt, latest) # save the training file
      print("Saved this evaluation to the latest save file")
      if avg_eval_losses < best_loss:
        best_loss = avg_eval_losses
        best = os.path.join(folder, "storiesFPGA_training_best.pt") # overwrite current best save
        torch.save(ckpt, best)
        print("And saved to best")
    model.train() # go back into train mode
  iterations += 1


dest = os.path.join(folder, "storiesFPGA_training_best.pt")
os.makedirs(folder, exist_ok = True) # making/remaking the path
torch.save(ckpt, dest) # save the training file
