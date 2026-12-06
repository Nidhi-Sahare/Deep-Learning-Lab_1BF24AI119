# Program 3

## Aim
Residual connections, fine-tuning and Grad-CAM

## Work
Compares plain and residual convolution blocks with batch normalization and augmentation. Evaluates pretrained MobileNetV3-small as a frozen feature extractor versus partial fine-tuning, and saves feature-map and Grad-CAM plots.

## Dataset and setup
Full training uses CIFAR-10 subsets and downloads pretrained weights for the transfer experiment. Demo plots are generated from untrained models and are not meaningful class explanations.

Run from this folder after installing the root `requirements.txt`.

```bash
python program.py --demo
python program.py
```

## Output from demo run
```text
saved=feature_gradcam_demo.png
saved=feature_gradcam_demo.png
plain_and_residual_smoke_test=passed
```

The output above is from a CPU smoke test. Full training metrics must be collected by running without `--demo`; no accuracy has been assumed.

The demo generates `feature_gradcam_demo.png` locally when run.

The demo image comes from random input and untrained weights. Run the full experiment for learned features.

![Demo feature map and Grad-CAM](feature_gradcam_demo.png)
