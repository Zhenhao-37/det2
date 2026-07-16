# Single-GPU HGD MoE Training Design

## Goal

Run the SAR/RGB HGD model on one GPU with the same effective batch and sample
coverage as the original eight-GPU schedule, while enabling Stage 2/3 MoE.

## Configuration

- Keep `source_ratio=[1, 1]` and two images per GPU iteration.
- Set `iters_per_epoch=35644`, derived from `(46260 + 25028) / 2`.
- Train for 12 epochs: `max_iters=427728`.
- Accumulate gradients for 8 iterations, giving an effective batch of 16.
- Configure dynamic loss scaling on the cumulative FP16 optimizer hook and
  omit top-level `fp16`, because this repository otherwise replaces the
  cumulative hook with the non-cumulative FP16 hook.
- Keep AdamW learning rate at `1e-4` because the effective batch matches the
  intended eight-GPU batch.
- Decay the learning rate after epochs 8 and 11.
- Enable MoE at Stage 2 blocks `[0, 2, 4, 6, 8]` and Stage 3 blocks `[0, 2]`,
  with 8 experts and top-2 routing. Stage 0 remains non-MoE for HGD sharing.

## Verification

- Parse the config and assert the schedule, accumulation, and MoE indices.
- Build the full detector and verify that MoE parameters exist.
- Run a synthetic mixed SAR/RGB training forward and require finite losses,
  including `loss_gate`.
