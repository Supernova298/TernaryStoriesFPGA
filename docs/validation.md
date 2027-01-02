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

The effect is not seen at first, because it is done in training. However, the same loss shows that it hasn't broken
(TernaryStoriesFPGA) supernovatic@studio TernaryStoriesFPGA % python model/eval_valid.py --ste                          /Users/supernovatic/Repo/TernaryStoriesFPGA/.venv/lib/python3.12/site-packages/torch/utils/data/dataloader.py:759: UserWarning: 'pin_memory' argument is set as true but not supported on MPS now, device pinned memory won't be used.
  super().__init__(loader)
Created a PretokDataset with rng seed 42
checkpoint   /Users/supernovatic/Repo/llama2.c/stories260K/stories260K.pt
device       mps, float32, seed 1337
batches      100 x 128 x 512 = 6,553,600 tokens
val loss     5.9658  (std err 0.0019)
perplexity   389.865
reported     1.2968  (best_val_loss stored in checkpoint)
time         20.4 s

but even before training, the gradients are no longer just zero, from "test_ste", which means it works
(TernaryStoriesFPGA) supernovatic@studio model % python test_ste.py
These need to be finite and have nonzero values
Weight gradients: tensor([[ 0.0054,  0.0493,  0.0295,  ..., -0.0685, -0.0054, -0.0343],
        [ 0.0017,  0.0156,  0.0093,  ..., -0.0217, -0.0017, -0.0108],
        [-0.0038, -0.0346, -0.0207,  ...,  0.0481,  0.0038,  0.0240],
        ...,
        [ 0.0022,  0.0202,  0.0121,  ..., -0.0281, -0.0022, -0.0141],
        [-0.0022, -0.0203, -0.0122,  ...,  0.0283,  0.0022,  0.0141],
        [ 0.0015,  0.0136,  0.0081,  ..., -0.0188, -0.0015, -0.0094]])
Activation gradients tensor([-4.2498e-03,  2.1868e-02,  2.6548e-03,  8.4036e-04,  5.1733e-04,
         1.0342e-02,  1.0807e-02, -9.1254e-03, -9.6860e-03, -1.1238e-02,
         4.8696e-03,  2.3037e-03,  7.7874e-03,  7.4013e-03, -1.4284e-03,
         1.0062e-02, -1.7004e-02,  1.0228e-03, -1.1332e-02, -5.1676e-03,
         5.8849e-03,  1.8058e-03,  6.4603e-03,  1.6889e-02,  5.2522e-04,
        -5.6840e-03, -1.4183e-03, -5.6852e-03, -9.5249e-03,  1.7800e-03,
         5.2322e-03, -7.4009e-03,  4.1320e-03, -2.5187e-03,  1.0062e-02,
         7.0719e-03,  1.2736e-02, -1.0318e-02, -1.1942e-02,  1.3376e-02,
         6.8179e-05, -1.8383e-02, -1.4254e-04,  1.2926e-02,  2.8863e-03,
         1.4829e-02, -1.2765e-02,  8.5041e-03,  4.4514e-03,  2.8710e-03,
        -9.9741e-03, -3.2737e-03,  1.6724e-02, -7.1384e-03, -3.6042e-03,
         1.3621e-02,  8.3917e-03, -5.6440e-03,  1.0226e-04, -9.1421e-03,
        -1.5704e-02, -1.7768e-02,  2.4477e-03, -5.4083e-03])

And now, after training with STE, we get vastly improved values:
(TernaryStoriesFPGA) supernovatic@studio TernaryStoriesFPGA % python model/eval_valid.py --ckpt checkpoints/storiesFPGA_training_best.pt --ste --seed 1337 --batch_size 128 --iters 100 --device auto
/Users/supernovatic/Repo/TernaryStoriesFPGA/.venv/lib/python3.12/site-packages/torch/utils/data/dataloader.py:759: UserWarning: 'pin_memory' argument is set as true but not supported on MPS now, device pinned memory won't be used.
  super().__init__(loader)
Created a PretokDataset with rng seed 42
checkpoint   /Users/supernovatic/Repo/TernaryStoriesFPGA/checkpoints/storiesFPGA_training_best.pt
device       mps, float32, seed 1337
batches      100 x 128 x 512 = 6,553,600 tokens
val loss     2.9386  (std err 0.0014)
perplexity   18.890
reported     2.9354  (best_val_loss stored in checkpoint)
time         19.7 s

and it produces this result
