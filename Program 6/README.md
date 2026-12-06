# Program 6

## Aim
SimpleRNN, LSTM and GRU

## Work
Compares three recurrent cells on a memory task, logs gradient norms and uses gradient clipping. For sentiment classification it handles padding via packed sequences and compares single-layer, stacked and bidirectional recurrent models, parameters and training time.

## Dataset and setup
The full run uses a 1,600-record subset of IMDb for training and 400 for testing. Execution time is hardware dependent. The demo memory run is only two epochs and is not a trained comparison.

Run from this folder after installing the root `requirements.txt`.

```bash
python program.py --demo
python program.py
```

## Output from demo run
```text
task=memory,kind=RNN,accuracy=0.543,gradient_norm=0.1259,time_s=0.01
task=memory,kind=LSTM,accuracy=0.504,gradient_norm=0.0302,time_s=0.05
task=memory,kind=GRU,accuracy=0.547,gradient_norm=0.0345,time_s=0.01
kind=RNN,masked_forward=passed,parameters=118082
kind=LSTM,masked_forward=passed,parameters=183746
kind=GRU,masked_forward=passed,parameters=161858
```

The output above is from a CPU smoke test. Full training metrics must be collected by running without `--demo`; no accuracy has been assumed.

## Verified execution screenshots

The image below captures the actual `python program.py --demo` output from a CPU-only GitHub Actions runner. These are smoke tests, **not full dataset training results**.

![Program 6 demo terminal output](assets/demo-output.png)
