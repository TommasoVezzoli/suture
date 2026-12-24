# SimpleCNN on CIFAR-10

A plain chain of two convolutions and three linear layers (552,714 parameters, top-1 0.8588).
`model.py` is the only definition of the architecture; the registry adapter in
[`networks/cifar.py`](../cifar.py) imports it and loads `checkpoints/simple_cnn_cifar10.pt` strictly.

```
model.py                     the architecture
train.py                     trains a new dense network: python networks/simplecnn/train.py --out new.pt
results/train_history.json   the per-epoch log of the run behind the committed results
checkpoints/                 the dense checkpoint
```
