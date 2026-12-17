# Where dropout is on or off during training in the UC-S2S V3 pipeline

Checked 2026-12-17 against the code in this worktree and, where they exist here, the run logs. The table covers training
steps only.

Freezing a module (`requires_grad=False`) and switching off its dropout (`.eval()`) are separate switches. A frozen
module in train mode still drops activations. In this code, `freeze_encoder()`
([networks/diffusion.py:899](../networks/diffusion.py#L899)) does both for the VAE and for the whole Pangu model
(`model_det`, encoder and decoder alike). The model's `train()` override
([networks/diffusion.py:935](../networks/diffusion.py#L935)) puts both back in eval mode every time it is called.

## Training steps, by stage

| Training stage | Pangu encoder | Pangu decoder | SI UNet | Where it is set |
|---|---|---|---|---|
| 1. Backbone pre-training (`train.py`) | **on** | **on** | not used | `model.train()`, [train.py:666](../train.py#L666) |
| 2. Backbone 1-step fine-tune → `ckpt_045732` (`det1step_cos_s0`, `det1step_cos_s0_cont`) | off | off | not used | `--dropout` defaults to `off` in `train_finetune_det_1step.py`; both runs' logs say "dropout/drop-path off (eval mode)" |
| 3. Latent SI fine-tune → `diff_ckpt_8001` (`train_diffusion.py`) | off (frozen) | not used | **on** | `freeze_encoder()`, [train_diffusion.py:233](../train_diffusion.py#L233), and the `train()` override |
| 4. CRPS decoder fine-tune (`train_finetune_rollout.py`) | off (frozen) | off (trainable) | **on** (frozen) | `freeze_encoder()`, [train_finetune_rollout.py:414](../train_finetune_rollout.py#L414); the UNet stays in PyTorch's default train mode |

The VAE is frozen and in eval mode in every stage, so its dropout is never on.

Dropout layers in the model:

| Part | Layers |
|---|---|
| Pangu encoder | 24 × Dropout(0.1), 13 × DropPath (0.029 to 0.2) |
| Pangu decoder | 1 × DropPath (0.029) |
| SI UNet | 15 × Dropout(0.1) |

## What this means

- **After backbone pre-training, the encoder's dropout is never on in a training step.** Stages 2–4 all run the Pangu
  model in eval mode.
- **The only dropout in the current training is the SI UNet's** (stages 3 and 4). In a one-step test it moves
  global-mean Z500 by only +0.1 gpm.
- **The decoder is trained on dropout-off latents.** Inference with MC dropout on (the V2 default for `base_latent si`,
  [inference_postprocess_si.py:130](../inference_postprocess_si.py#L130)) feeds it a shifted latent it never saw in
  training. That shift drives the cold, low drift: about −2.3 gpm per step in global-mean Z500, building to about
  −42 gpm by day 45. Running inference with `--mc_dropout=off`, as the 2020 V3 hindcasts do, matches training.

## Caveat

Stage 1 is checked from the code only. The V2 backbone was pre-trained on the DSI cluster, whose logs are not available
on this machine.
