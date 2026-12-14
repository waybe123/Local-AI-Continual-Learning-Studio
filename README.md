# Local AI Continual Learning Studio

Study catastrophic forgetting in a local task stream. Compare algorithms under identical initial weights, task order and current-task minibatches.

## Windows 10/11 x64

Extract the entire ZIP to a short writable path such as C:\Studios\Continual. Compare Get-FileHash -Algorithm SHA256 with SHA256SUMS.txt before launching LocalAIContinualLearningStudio.exe. Keep the console open. Use Exit in the browser to stop the local service. Reopen saved sessions from the top menu. Open exports shows the private local directory. Use a separate directory for each installation.

The embedded Python 3.12 CPU build needs no Python or Node installation. A Microsoft Visual C++ x64 runtime may be required. First use of MNIST downloads about 11 MB from the Keras mirror. Subsequent experiments run offline. The SHA-256 check covers the complete archive. Custom folders need no download. Run only one session per directory.

## Source and packaging

Use 64-bit Python 3.12 in an isolated environment.

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python test.py
python app.py
```

For NVIDIA training substitute torch 2.7.1+cu126 and the cu126 wheel index in a separate environment with a compatible driver. The portable CPU build cannot select CUDA. For a portable build extract the official Python 3.12.10 Windows x64 embedded runtime into a clean directory, enable import site in python312._pth and install the pinned dependencies under Lib/site-packages with pip --target. Use a machine with .NET Framework 4.x csc.exe.

```powershell
python build.py C:\build\runtime studio.zip
Get-FileHash studio.zip
# After extraction
.\LocalAIContinualLearningStudio.exe --test
```

The frontend is static HTML, CSS and JavaScript served from memory on loopback. A single worker writes each run into a numbered directory. Stop is cooperative. Keep the browser open until completion. See [security](SECURITY.md) and [notices](THIRD_PARTY.md).

![Live application](screen.png)

## Start a study

Open Task sequence, Model & training and Learning strategy. The default study uses five disjoint digit pairs and compares all methods. Select a method above the matrix to inspect retention. Choose a single method to explore different budgets, then switch runs in history. The weights from each stage are available as Safetensors. Metrics, history, accuracy matrices and reports are in the numbered export folder.

```mermaid
graph LR
 Train --> Tasks --> Update --> FrozenEvaluation --> Matrix
 Update --> Checkpoint
 Update --> Memory --> Update
 Matrix --> Reports
```

Class mode always predicts over the full label set without a test task ID. Task mode masks outputs to the given task classes at training and evaluation. Permuted and Rotated are domain shifts with the same labels and no evaluation mask. Do not pool these scores. Custom folders use parent names as classes and a deduplicated 80/20 split. Provide enough examples per class. MNIST uses its official train and test partitions, at most 400 evaluation examples per task. No test samples enter replay or teacher training. Custom order takes a one-based permutation. Stored task IDs in JSON are zero-based.

## Algorithms

- Naive updates only on current training examples.
- Replay concatenates past training pixels in addition to the standard batch. Ratio 0.5 adds half a batch. Reservoir retains a uniform stream sample. Random replaces a uniformly chosen slot at every arrival after capacity. Balanced preferentially replaces a majority label. Buffer bytes cover image tensors only.
- EWC sums diagonal quadratic penalties at all previous snapshots. Each diagonal estimates the average squared individual log likelihood gradient over up to 32 training examples. The factor is lambda / 2. Layer statistics are descriptive.
- LwF freezes a teacher after each task. It adds temperature-squared KL on current inputs over previous outputs, averaging separate heads in Task mode.
- Joint trains with unrestricted access to all training tasks for the same epoch count. It is a reference with no sequential forgetting score.

For stage i and task j, A[i,j] is test accuracy. Average is the unweighted mean over seen tasks. Forgetting averages max A[k,j] for k from j to i minus A[i,j] over earlier tasks. BWT averages A[i,j] minus A[j,j] over earlier tasks. The plot starts forgetting at zero for display. No forward transfer estimate. Timing includes evaluation and checkpoint writing. RSS is sampled after epochs, CUDA allocation excludes driver overhead. Benchmark scripts are benchmark.py and sensitivity.py.

[Measured results and limitations](DEVELOPMENT_STATUS.md)

