---
name: training-monitor
description: Monitor background model training processes, generate metrics reports, and troubleshoot execution errors.
---

# Training Monitor & Background Execution Pipeline

This skill provides instructions on how to run a background daemon script (`monitor_training.py` or a custom tracker) to monitor training processes. The daemon parses log files, plots metrics, and generates progress reports. By delegating tracking to this background daemon, the agent can report initial setup and then immediately go idle/exit, saving a massive amount of tokens.

---

## 1. Managed Background Training

When an agent launches any long-running training or evaluation process, it **MUST** run it under a durable background manager (`tmux`, `screen`, `nohup`, or `setsid`) instead of attaching it directly to the agent/Cursor/SSH process tree. Prefer `tmux` when available because the session can be reattached and inspected later.

Do not start training with a plain foreground command or with only `cmd > log 2>&1 &` from the agent shell. That form can still remain coupled to the agent process and may be interrupted if the agent, Cursor server, or SSH parent process exits.

Preferred `tmux` pattern:

```bash
# 1. Start training inside a named detached tmux session
tmux new-session -d -s <session_name> \
  "cd <project_root> && <ENV_PYTHON> scripts/run_training.py --config configs/project_config.json > train.log 2>&1"

# 2. Discover the training PID for the monitor
TRAIN_PID=$(pgrep -f "scripts/run_training.py --config configs/project_config.json" | tail -n 1)

# 3. Start the monitor in its own detached tmux session
tmux new-session -d -s <session_name>_monitor \
  "cd <project_root> && <ENV_PYTHON> scripts/monitor_training.py \
    --config configs/project_config.json \
    --train_pid ${TRAIN_PID} \
    --patience 30 \
    --interval 60 \
    --report_output documents/training_report.md \
    --plot_output documents/loss_curve.png > monitor.log 2>&1"
```

If `tmux` is unavailable, use `screen -dmS`, `nohup`, or `setsid` and verify that stdin is detached and stdout/stderr are redirected to log files:

```bash
# Fallback: nohup
nohup <ENV_PYTHON> scripts/run_training.py --config configs/project_config.json \
  > train.log 2>&1 < /dev/null &
TRAIN_PID=$!

# Fallback: setsid
setsid <ENV_PYTHON> scripts/monitor_training.py \
  --config configs/project_config.json \
  --train_pid $TRAIN_PID \
  --patience 30 \
  --interval 60 \
  --report_output documents/training_report.md \
  --plot_output documents/loss_curve.png \
  > monitor.log 2>&1 < /dev/null &
```

After launch, verify process durability with `ps -o pid,ppid,pgid,sid,stat,tty,cmd -p <PID>` or `pstree -asp <PID>`. The training process should not be a direct child of the agent shell, should have no controlling TTY for unattended runs, and should write logs/checkpoints to known paths.

> [!TIP]
> **Saving Tokens**: Once both the training and the monitor daemon are running in the background, the agent should **not** poll the outputs in a loop. Instead:
> 1. Report that the training and monitor have been successfully started.
> 2. Use the `schedule` tool to set a one-shot reminder timer (e.g. for 15-30 minutes) to check in on the training progress later.
> 3. Stop calling tools and finish the turn to go idle.

---

## 2. Monitor Daemon Features

* **Epoch Progress Extraction**: Extracts epoch indices, learning rate, training loss, validation loss, and target validation metrics from the log file.
* **Metric Plotting**: Dynamically generates loss and metrics curves, saving the chart to the designated path (e.g. `loss_curve.png`).
* **Early Stopping**: If the validation score does not improve for `--patience` epochs, or if NaN loss values are detected, the daemon automatically kills the training PID.
* **Markdown Report**: Generates and updates a comprehensive markdown document (e.g. `training_report.md`) detailing the current status, epoch summary table, and embed link to the loss curve plot.

---

## 3. Troubleshooting & Error Diagnosis Guide

During dataset preprocessing and model training, various codebase and runtime errors may occur. The following guidelines describe how to detect, analyze, and resolve these issues:

### 3.1 ValueError: too many fds / Too many open files
*   **Phenomenon**: The training script crashes when initializing the DataLoader iterator or spawning subprocesses, raising `ValueError: too many fds` in `multiprocessing/forkserver.py` or `OSError: [Errno 24] Too many open files`.
*   **Root Cause**: When a dataset preloads all slices/volumes into memory as PyTorch Tensors, PyTorch allocates shared memory areas for these Tensors to optimize inter-process communication. Each shared memory Tensor holds one or more file descriptors (FDs). If `num_workers > 0` is set in the `DataLoader`, spawning worker processes via the `forkserver` or `spawn` methods triggers passing all of these open FDs to child processes, quickly exceeding the system FD limit.
*   **Resolution Strategy**:
    1.  **Set `num_workers = 0`**: Since all data slices are already resident in RAM, there is no disk I/O bottlenecks. Loading data on the main thread avoids the overhead of multiprocessing, resolves the shared memory FD leak, and is often faster.
    2.  **Explicit File Closing**: For medical image readers (e.g. `nibabel`), make sure to uncache and close file handles immediately after fetching arrays.
        ```python
        img = nib.load(file_path)
        data = np.copy(img.get_fdata())
        img.uncache() # releases references and closes internal gzipped files
        ```

### 3.2 CUDA Out of Memory (OOM)
*   **Phenomenon**: PyTorch training raises `RuntimeError: CUDA out of memory. Tried to allocate...`.
*   **Resolution Strategy**:
    1.  **Reduce Batch Size**: Lower the `batch_size` in the `DataLoader` configuration (e.g. from 32 to 16 or 8).
    2.  **Input Resizing/Cropping**: Large spatial sizes consume exponential memory. Crop or resize inputs to a smaller resolution (e.g. `256x256` or `128x128`) during preprocessing.
    3.  **Clear CUDA Cache**: Call `torch.cuda.empty_cache()` at the end of each validation loop or epoch.
    4.  **Mixed Precision**: Enable automatic mixed precision (AMP) using `torch.cuda.amp.autocast()` to reduce memory consumption.

### 3.3 Strict Split Overlap / Data Leakage
*   **Phenomenon**: The preprocessor detects overlapping case IDs in the generated split configurations or the validation score is unrealistically perfect (near 1.0) while generalizing poorly to new datasets.
*   **Resolution Strategy**:
     1.  Always verify that the intersection of training cases and validation cases is empty before starting training.
     2.  Implement an automated check in the initialization script to raise an error if any overlapping Case ID is found.

### 3.4 RuntimeError: stack expects each tensor to be equal size
*   **Phenomenon**: When launching a custom PyTorch 2D training loop, the Dataloader raises `RuntimeError: stack expects each tensor to be equal size, but got [C, H1, W1] at entry 0 and [C, H2, W2] at entry 1` during batch collation.
*   **Root Cause**: In medical imaging datasets (e.g. MnM_EDES), scans from different patients or scanner vendors naturally possess varying spatial dimensions (height and width). While standard nnUNet resamples all cases during its preprocessing planner stage, custom PyTorch models or raw slice datasets will contain slices of different sizes. Stacking these varying-size tensors into a single batch in PyTorch's `DataLoader` fails because collation requires tensors to have matching dimensions.
*   **Resolution Strategy**:
    1.  **Uniform Spatial Resizing**: During slice extraction or dataset loading, interpolate all slice image tensors and label tensors to a fixed uniform spatial size (e.g. `256x256` or `196x196`).
    2.  **Safe Interpolation Modes**: When interpolating, use `bilinear` or `trilinear` modes for image arrays, but **always** use `nearest` neighbor interpolation for ground-truth integer labels to prevent corrupting discrete class values.
        ```python
        import torch.nn.functional as F
        img_t = F.interpolate(img_t.unsqueeze(0), size=(256, 256), mode='bilinear', align_corners=False).squeeze(0)
        lab_t = F.interpolate(lab_t.unsqueeze(0).unsqueeze(0).float(), size=(256, 256), mode='nearest').squeeze(0).squeeze(0).long()
        ```
    3.  **Alternative Padding**: If interpolation is undesirable, pad slices dynamically to the maximum spatial dimensions found in the batch or dataset before collation.
