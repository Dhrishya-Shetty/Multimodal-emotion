import torch
sd = torch.load("best_model_6class.pth", map_location="cpu")
sd = sd.get("model_state_dict", sd)
total = 0
for k, v in sd.items():
    if v.dtype.is_floating_point and "running_" not in k:
        total += v.numel()
    print(k, tuple(v.shape))
print("TOTAL:", total)