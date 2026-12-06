# Program 2

## Aim
NumPy convolution and CIFAR-10 CNN

## Work
Implements valid/padded convolution and max pooling with NumPy, investigates kernel size, padding and stride, inspects a Hugging Face dataset card and loads CIFAR-10 for CNN classification.

## Dataset and setup
The full run downloads CIFAR-10 and accesses Hugging Face for dataset metadata. CNN trains on 4,000 samples and evaluates on 1,000 test samples.

Run from this folder after installing the root `requirements.txt`.

```bash
python program.py --demo
python program.py
```

## Output from demo run
```text
kernel=3,stride=1,padding=0,shape=(3, 3)
kernel=3,stride=2,padding=1,shape=(3, 3)
kernel=2,stride=1,padding=0,shape=(4, 4)
convolution=
 [[ 6.  7.  8.]
 [11. 12. 13.]
 [16. 17. 18.]]
maxpool=
 [[ 6.  8.]
 [16. 18.]]
cnn_smoke_test=passed
```

The output above is from a CPU smoke test. Full training metrics must be collected by running without `--demo`; no accuracy has been assumed.

## Verified execution screenshots

The image below captures the actual `python program.py --demo` output from a CPU-only GitHub Actions runner. These are smoke tests, **not full dataset training results**.

![Program 2 demo terminal output](assets/demo-output.png)
