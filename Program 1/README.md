# Program 1

## Aim
Gradient descent and MLP on Fashion-MNIST

## Work
Shows batch, stochastic and mini-batch gradient descent on a linear toy dataset. Fashion-MNIST experiments compare SGD with momentum, Adam and RMSprop, scheduled learning rate, dropout, explicit L2 penalty, augmentation, early stopping and plain versus residual MLPs.

## Dataset and setup
Fashion-MNIST is downloaded by torchvision. Training uses 2,400 images and 600 held-out images. The seed and splits are shared.

Run from this folder after installing the root `requirements.txt`.

```bash
python program.py --demo
python program.py
```

## Output from demo run
```text
batch_size=20,weight=2.995,bias=0.985
batch_size=1,weight=3.000,bias=1.000
batch_size=5,weight=3.000,bias=1.000
mlp_smoke_test=passed,output_shape=(64, 10)
```

The output above is from a CPU smoke test. Full training metrics must be collected by running without `--demo`; no accuracy has been assumed.

## Verified execution screenshots

The image below captures the actual `python program.py --demo` output from a CPU-only GitHub Actions runner. These are smoke tests, **not full dataset training results**.

![Program 1 demo terminal output](assets/demo-output.png)
