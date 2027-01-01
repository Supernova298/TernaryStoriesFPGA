Karparthy reports a validation error of 1.2968, so that's the benchmark "perfect" goal.

First data check, actual stories260k: 1.2965, through eval_valid.py.
(TernaryStoriesFPGA) supernovatic@studio model % python eval_valid.py
/Users/supernovatic/Repo/TernaryStoriesFPGA/.venv/lib/python3.12/site-packages/torch/utils/data/dataloader.py:759: UserWarning: 'pin_memory' argument is set as true but not supported on MPS now, device pinned memory won't be used.
  super().__init__(loader)
Created a PretokDataset with rng seed 42
checkpoint   /Users/supernovatic/Repo/llama2.c/stories260K/stories260K.pt
device       mps, float32, seed 1337
batches      100 x 128 x 512 = 6,553,600 tokens
val loss     1.2965  (std err 0.0015)
perplexity   3.657
reported     1.2968  (best_val_loss stored in checkpoint)
time         14.6 s

First, quantizing the attention weight matricies to Ternary:

After quantizing the weights, the validation loss is considerably worse at 5.96
checkpoint   /Users/supernovatic/Repo/TernaryStoriesFPGA/checkpoints/stories260k_ternary.pt
device       mps, float32, seed 1337
batches      100 x 128 x 512 = 6,553,600 tokens
val loss     5.9651  (std err 0.0019)
perplexity   389.603
reported     1.2968  (best_val_loss stored in checkpoint)
time         13.8 s

The percentage of zeroes is about 31.01%

The output of the model thusfar. Expected, but the loss of clarity in the attention weights really messed it up
(TernaryStoriesFPGA) supernovatic@studio llama2.c % python sample.py --checkpoint=../TernaryStoriesFPGA/checkpoints/stories260k_ternary.pt --tokenizer=stories260K/tok512.model --temperature=0.0 --max_new_tokens=257
Overriding: checkpoint = ../TernaryStoriesFPGA/checkpoints/stories260k_ternary.pt
Overriding: tokenizer = stories260K/tok512.model
Overriding: temperature = 0.0
Overriding: max_new_tokens = 257
Once upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon
---------------

Now, quantizing the activations in inference to int8:

The weights are just barely worse than the unmodified version, since this is without the ternary weights
(TernaryStoriesFPGA) supernovatic@studio TernaryStoriesFPGA % python model/eval_valid.py --quantize_activations
/Users/supernovatic/Repo/TernaryStoriesFPGA/.venv/lib/python3.12/site-packages/torch/utils/data/dataloader.py:759: UserWarning: 'pin_memory' argument is set as true but not supported on MPS now, device pinned memory won't be used.
  super().__init__(loader)
Created a PretokDataset with rng seed 42
checkpoint   /Users/supernovatic/Repo/llama2.c/stories260K/stories260K.pt
device       mps, float32, seed 1337
batches      100 x 128 x 512 = 6,553,600 tokens
val loss     1.2972  (std err 0.0015)
perplexity   3.659
reported     1.2968  (best_val_loss stored in checkpoint)
time         15.8 s

No story since these are not saved, and done in-runtime

With both of them combined, it gets predictably worse than just the ternary, but only slightly
(TernaryStoriesFPGA) supernovatic@studio TernaryStoriesFPGA % python model/eval_valid.py --ckpt checkpoints/stories260k_ternary.pt --quantize_activations
/Users/supernovatic/Repo/TernaryStoriesFPGA/.venv/lib/python3.12/site-packages/torch/utils/data/dataloader.py:759: UserWarning: 'pin_memory' argument is set as true but not supported on MPS now, device pinned memory won't be used.
  super().__init__(loader)
Created a PretokDataset with rng seed 42
checkpoint   /Users/supernovatic/Repo/TernaryStoriesFPGA/checkpoints/stories260k_ternary.pt
device       mps, float32, seed 1337
batches      100 x 128 x 512 = 6,553,600 tokens
val loss     5.9658  (std err 0.0019)
perplexity   389.873
reported     1.2968  (best_val_loss stored in checkpoint)
time         15.8 s

Next, in order to lower the loss, we retrain the model on the ternary values. Issues with the rounding ignoring
or exaggerating values is a large issue, but the training model uses the gradient of the rounding function, which due
to how stepwise 3 values is, is only zero or undefined

To fix this, we use the straight-through estimator, training on float values but grading on ternary ones, so the math
works and small adjustments work, through QAT. Retrain with the goal of ternary, then actually quantize it after
