# models/

Deep-learning baselines compared against the connectome-wired fly circuit:

- `window.py` — Sliding 6-frame window extractor (`frames_in_window=6`, `frame_stride=3`, spanning 16 frames / ~0.5 s at 30 fps) and training labels (`y_trigger`, `y_side`, `side_mask`).
- `cnn.py` — `SmallCNN` (4-block conv stack with `trigger_head` and `side_head`) and `TorchWindowController` (implements the `sim.closed_loop.Controller` protocol).
- `resnet_temporal.py` — `ResNet18Temporal` (frozen ImageNet ResNet-18 backbone + 1-layer GRU + dual heads; includes a pure-PyTorch fallback backbone when `pretrained=False` and `torchvision` is unavailable locally).
- `train.py` — Memory-efficient `EpisodeWindowDataset` (compact `uint8` frame store) and `train_budget()` implementing the pre-registered `lr × wd` grid search with early stopping. Small budgets (`10`, `30`): stratified 5-fold CV picks the epoch count, then the model is trained on all episodes.
