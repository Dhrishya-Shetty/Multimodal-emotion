@echo off
for %s in (0 1 2) do (
  for %%m in (audio fusion concat visual) do (
    if not exist results\%%m_seed%%s.json python train_fusion.py --mode %%m --seed %%s --epochs 15
  )
)
python train_fusion.py --aggregate