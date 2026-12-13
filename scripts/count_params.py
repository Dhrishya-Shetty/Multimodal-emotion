import torch, glob

for f in sorted(glob.glob(r'results\*_seed*.pth')):
    sd = torch.load(f, map_location='cpu')
    if isinstance(sd, dict):
        for k in ('model_state_dict', 'state_dict', 'model'):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    if not isinstance(sd, dict):
        print(f, 'not a state dict:', type(sd))
        continue
    n = sum(v.numel() for k, v in sd.items()
            if hasattr(v, 'numel')
            and not k.endswith(('running_mean', 'running_var', 'num_batches_tracked')))
    print(f, n)