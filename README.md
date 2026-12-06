# Deep Learning Lab

Self learning lab programs for continuous evaluation.

Each folder contains `program.py` and a short README with the aim, commands, and verified demo output.

Install dependencies with `pip install -r requirements.txt`. Run each program from its own directory. `--demo` works without downloading the training datasets. Running without `--demo` starts the dataset experiments and can take longer on CPU.

| Folder | Experiment |
|---|---|
| Program 1 | Gradient descent, MLP optimizers, regularization, early stopping |
| Program 2 | Hugging Face Hub, NumPy convolution/pooling, CIFAR-10 CNN |
| Program 3 | Residual CNN, augmentation, batch normalization, transfer learning, Grad-CAM |
| Program 4 | AG News, multi-kernel CNN, gated convolution ablation |
| Program 5 | NumPy RNN, BPTT, gradient check, MFCC spoken digits |
| Program 6 | RNN/LSTM/GRU memory and sentiment experiments |

Output values depend on versions, device, random seed and dataset availability. Demo results below were executed with CPU; they are not model benchmarks.