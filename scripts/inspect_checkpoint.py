"""Inspect SHEPHERD checkpoint to extract exact hyperparameters and state_dict keys."""
import torch
import sys

ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "data/shepherd/pretrain.ckpt"
print(f"Loading checkpoint: {ckpt_path}")

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

print("\n=== Top-level keys ===")
for k in ckpt.keys():
    print(f"  {k}")

if "hyper_parameters" in ckpt:
    hp = ckpt["hyper_parameters"]
    print("\n=== Hyperparameters ===")
    if "hp_dict" in hp:
        for k, v in sorted(hp["hp_dict"].items()):
            print(f"  {k}: {v}")
    else:
        for k, v in sorted(hp.items()):
            print(f"  {k}: {v}")

if "state_dict" in ckpt:
    sd = ckpt["state_dict"]
elif "model_state_dict" in ckpt:
    sd = ckpt["model_state_dict"]
else:
    sd = ckpt

print(f"\n=== State dict: {len(sd)} keys ===")
for k, v in sorted(sd.items()):
    if hasattr(v, "shape"):
        print(f"  {k}: {list(v.shape)}")
    else:
        print(f"  {k}: {type(v).__name__}")
