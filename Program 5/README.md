# Program 5

## Aim
NumPy RNN and backpropagation through time

## Work
Implements a tanh RNN, softmax cross entropy, manual backpropagation through time and finite-difference gradient checking. Uses MFCC sequences from Free Spoken Digit Dataset and plots the first five hidden activations across frames.

## Dataset and setup
The full run downloads the Free Spoken Digit Dataset ZIP and uses up to 300 recordings. The small sample size is for lab demonstration, not a reliable speech benchmark.

Run from this folder after installing the root `requirements.txt`.

```bash
python program.py --demo
python program.py
```

## Output from demo run
```text
analytic_gradient=-0.02114821,numeric_gradient=-0.02114821,error=3.31e-12
loss_before= 0.69524
loss_after= 0.1351
```

The output above is from a CPU smoke test. Full training metrics must be collected by running without `--demo`; no accuracy has been assumed.

## Verified execution screenshots

The image below captures the actual `python program.py --demo` output from a CPU-only GitHub Actions runner. These are smoke tests, **not full dataset training results**.

![Program 5 demo terminal output](assets/demo-output.png)
