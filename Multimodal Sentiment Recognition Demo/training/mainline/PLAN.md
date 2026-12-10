# Demo model retraining, 2026-12-04

User authorized retraining on the new GPU instance. No passwords are stored here.

- Host: connect.bjb1.seetacloud.com, SSH port 56408.
- GPU: one idle RTX 4080 family GPU, 32,760 MiB VRAM; memory limit 66,571,993,088 bytes.
- Run root: /root/autodl-tmp/LJEXP/openclaw/runs/tce_demo_20261204.
- Storage: verified writable designated AutoDL data disk, 50 GiB free at preflight; no /mnt data mounts on this image. Estimate 30 GB including environment, datasets, checkpoint/resume and temp files; reserve 10 GB. No existing datasets or runs removed.
- Conda environment: migrate already validated /root/autodl-tmp/envs/dasco-eval to the identical prefix. Python 3.10, torch 2.5.1+cu121, transformers 4.46.3, numpy 1.26.4. A fresh environment was created under openclaw/envs/tce-demo but its slow PyTorch installer was stopped before use; it is retained.
- Source: released 03_method_code/tce_utility; DASCO source from the previous validated experiment; full original teacher checkpoint strictly loaded, frozen. Train only adapter, utility and gate.
- Fixed demo seed 1200, 3 epochs, original hyperparameters; dev Acc then Macro-F1 with earlier tie retained. Test opened after dev selection is locked. This is one new demo run, not a three-seed paper reproduction or a claim to reproduce exactly the old case values.
- Original author assets are required for input compatibility; known local assets transferred, missing train/dev downloaded from their existing official-source manifest and verified against historical SHA-256. No substitution by an unverified dataset mirror.
- Smoke required: exact zero-initialized teacher preservation, finite adapter gradients, frozen-backbone gradients absent, logits independent of labels.
- Keep complete best checkpoint, training logs, inputs/config/code hashes, dev/test predictions, and a portable adapter export. Connect the new checkpoint to the demo only after validation.
- Original DASCO consumes image token features and dependency-parsed text. Arbitrary new images still require compatible CLIP-bigG preprocessing; retraining the adapter alone must not be represented as providing that preprocessing.
