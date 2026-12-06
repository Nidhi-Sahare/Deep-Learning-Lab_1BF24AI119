# Program 4

## Aim
Multi-kernel 1D CNN for AG News

## Work
Compares a mean-pooled embedding classifier, multi-kernel convolution with sizes 3/5/7, and a gated-convolution extension. Evaluation on clean and misspelled text is an ablation of the extension.

## Dataset and setup
The full run downloads AG News through the datasets library, trains on 4,000 examples and evaluates on 1,000. The spelling perturbation is random but seeded.

Run from this folder after installing the root `requirements.txt`.

```bash
python program.py --demo
python program.py
```

## Output from demo run
```text
model=mean,parameters=3460,shape=(4, 4)
model=cnn,parameters=65604,shape=(4, 4)
model=gated,parameters=69764,shape=(4, 4)
noise_example=cSience tecnhology markest and sporst updtaes
```

The output above is from a CPU smoke test. Full training metrics must be collected by running without `--demo`; no accuracy has been assumed.

## Verified execution screenshots

The image below captures the actual `python program.py --demo` output from a CPU-only GitHub Actions runner. These are smoke tests, **not full dataset training results**.

![Program 4 demo terminal output](assets/demo-output.png)
