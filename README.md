# Lightweight audio-visual emotion recognition: concatenation vs Transformer fusion

Code for the paper "Lightweight Audio–Visual Emotion Recognition: Concatenation versus
Transformer Fusion under Actor-Independent Evaluation" (JDSIS).

Datasets (not included): RAVDESS https://doi.org/10.5281/zenodo.1188976 and
CREMA-D https://doi.org/10.1109/TAFFC.2014.2336244

Steps
1. python preprocess_ravdess.py --root <RAVDESS videos> --out data/processed/ravdess
2. python preprocess_cremad.py  --root <CREMA-D VideoFLV> --out data/processed/cremad
3. python train_fusion.py --mode {audio|visual|concat|fusion} --seed {0|1|2}
4. python train_fusion.py --aggregate
5. python make_predictions.py        # per-clip test predictions from the checkpoints
6. python significance.py results/test_predictions.npz
7. python benchmark_latency.py, class_counts.py, audio_length_stats.py

The actor-independent split is fixed (seed 0) and stored in results/split_actors.json.
Environment: Python 3.9, PyTorch 2.8.0 (CPU), NumPy 2.0.2, librosa, OpenCV.
