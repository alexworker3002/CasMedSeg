import os
import sys
import json
import time
import math
import argparse
import subprocess
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Background training monitor daemon for nnU-Net v2.")
    parser.add_argument("--config", type=str, required=True, help="Path to project config JSON file.")
    parser.add_argument("--train_pid", type=int, default=None, help="PID of the active training process.")
    parser.add_argument("--patience", type=int, default=30, help="Epoch patience for early stopping.")
    parser.add_argument("--interval", type=int, default=60, help="Polling interval in seconds.")
    parser.add_argument("--report_output", type=str, default="documents/training_report.md", help="Path to output markdown report.")
    parser.add_argument("--plot_output", type=str, default="documents/loss_curve.png", help="Path to output loss curve chart.")
    parser.add_argument("--log_file", type=str, default=None, help="Explicit path to nnUNet training log file.")
    parser.add_argument("--stop_on_nan", action="store_true", default=True, help="Automatically kill training if NaN loss is detected.")
    return parser.parse_args()

def find_train_pid(dataset_id):
    # Scan /proc for running nnUNetv2_train process with dataset_id
    for pid_dir in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(pid_dir.name)
            cmdline_file = pid_dir / "cmdline"
            if cmdline_file.exists():
                cmdline = cmdline_file.read_bytes().replace(b'\x00', b' ').decode('utf-8', errors='ignore')
                if "nnUNetv2_train" in cmdline and str(dataset_id) in cmdline:
                    return pid
        except (ValueError, OSError, PermissionError):
            continue
    return None

def is_process_running(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def kill_process(pid):
    try:
        import signal
        os.kill(pid, signal.SIGTERM)
        time.sleep(2)
        if is_process_running(pid):
            os.kill(pid, signal.SIGKILL)
        print(f"Killed training process with PID {pid}")
        return True
    except Exception as e:
        print(f"Failed to kill process {pid}: {e}")
        return False

def find_latest_log(config):
    nnunet_results = os.environ.get("nnUNet_results", "nnUNet_data/nnUNet_results")
    results_dir = Path(config.get("nnunet_results_dir", nnunet_results))
    
    if not results_dir.exists():
        return None
        
    log_files = list(results_dir.glob("**/training_log.txt"))
    if not log_files:
        return None
        
    # Sort by modification time, latest first
    log_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return log_files[0]

def parse_log(log_path):
    epochs_data = []
    current_epoch = None
    
    if not log_path or not os.path.exists(log_path):
        return epochs_data
        
    with open(log_path, 'r', errors='ignore') as f:
        for line in f:
            line = line.strip()
            # Split time prefix and check for Epoch start
            if ": Epoch " in line:
                parts = line.split(": Epoch ")
                try:
                    epoch_num = int(parts[-1])
                    current_epoch = {
                        "epoch": epoch_num,
                        "lr": None,
                        "train_loss": None,
                        "val_loss": None,
                        "mean_dice": None
                    }
                    epochs_data.append(current_epoch)
                except ValueError:
                    pass
            elif current_epoch is not None:
                if "Current learning rate:" in line:
                    parts = line.split("Current learning rate:")
                    try:
                        current_epoch["lr"] = float(parts[-1].strip())
                    except ValueError:
                        pass
                elif "train_loss" in line:
                    val_part = line.split("train_loss")[-1].replace(":", "").strip()
                    try:
                        current_epoch["train_loss"] = float(val_part)
                    except ValueError:
                        pass
                elif "val_loss" in line:
                    val_part = line.split("val_loss")[-1].replace(":", "").strip()
                    try:
                        current_epoch["val_loss"] = float(val_part)
                    except ValueError:
                        pass
                elif "Mean pseudo dice" in line or "mean_dice" in line or "Mean dice" in line:
                    val_part = line.split("dice")[-1].replace(":", "").strip()
                    try:
                        current_epoch["mean_dice"] = float(val_part)
                    except ValueError:
                        pass
                        
    # Filter out empty or partial epochs
    return [e for e in epochs_data if e["train_loss"] is not None]

def plot_curves(epochs, output_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        epochs_idx = [e["epoch"] for e in epochs]
        train_losses = [e["train_loss"] for e in epochs]
        val_losses = [e["val_loss"] for e in epochs if e["val_loss"] is not None]
        val_loss_epochs = [e["epoch"] for e in epochs if e["val_loss"] is not None]
        dices = [e["mean_dice"] for e in epochs if e["mean_dice"] is not None]
        dice_epochs = [e["epoch"] for e in epochs if e["mean_dice"] is not None]
        
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        # Plot losses on the left y-axis
        color = 'tab:red'
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss', color=color)
        ax1.plot(epochs_idx, train_losses, label='Train Loss', color='lightcoral', linestyle='--')
        if val_losses:
            ax1.plot(val_loss_epochs, val_losses, label='Val Loss', color=color, linewidth=2)
        ax1.tick_params(axis='y', labelcolor=color)
        
        # Plot Dice on the right y-axis if present
        ax2 = None
        if dices:
            ax2 = ax1.twinx()
            color = 'tab:blue'
            ax2.set_ylabel('Mean Pseudo Dice', color=color)
            ax2.plot(dice_epochs, dices, label='Val Dice', color=color, linewidth=2)
            ax2.tick_params(axis='y', labelcolor=color)
            ax2.set_ylim(0.0, 1.05)
            
        fig.tight_layout()
        plt.title('nnU-Net Training Progress')
        
        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        if ax2 is not None:
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        else:
            ax1.legend(lines1, labels1, loc='upper left')
            
        # Ensure output folder exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=100)
        plt.close()
        print(f"Loss curve plotted and saved to {output_path}")
    except Exception as e:
        print(f"Failed to plot curves: {e}")

def generate_report(epochs, report_path, plot_path, is_running, reason=None):
    try:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        
        status_str = "🟢 Running" if is_running else f"🔴 Stopped ({reason or 'Finished/Interrupted'})"
        
        lines = []
        lines.append("# nnU-Net Training Progress Report\n")
        lines.append(f"**Status**: {status_str}\n")
        
        if epochs:
            latest = epochs[-1]
            vl_str = f"{latest['val_loss']:.4f}" if latest['val_loss'] is not None else "N/A"
            dc_str = f"{latest['mean_dice']:.4f}" if latest['mean_dice'] is not None else "N/A"
            lr_str = f"{latest['lr']:.6f}" if latest['lr'] is not None else "N/A"
            
            lines.append(f"**Latest Progress Summary**:")
            lines.append(f"* **Epoch**: {latest['epoch']}")
            lines.append(f"* **Train Loss**: {latest['train_loss']:.4f}")
            lines.append(f"* **Val Loss**: {vl_str}")
            lines.append(f"* **Mean Dice**: {dc_str}")
            lines.append(f"* **Learning Rate**: {lr_str}")
            lines.append("\n")
            
        # Embed chart if it exists
        if plot_path and os.path.exists(plot_path):
            rel_plot_path = os.path.relpath(plot_path, start=report_file.parent)
            lines.append(f"## Loss & Metrics Curve\n")
            lines.append(f"![Loss Curve]({rel_plot_path})\n")
            
        lines.append("## Epoch History\n")
        lines.append("| Epoch | Learning Rate | Train Loss | Val Loss | Mean Dice |")
        lines.append("|---|---|---|---|---|")
        
        for e in reversed(epochs):
            lr_str = f"{e['lr']:.6f}" if e['lr'] is not None else "N/A"
            vl_str = f"{e['val_loss']:.4f}" if e['val_loss'] is not None else "N/A"
            dc_str = f"{e['mean_dice']:.4f}" if e['mean_dice'] is not None else "N/A"
            lines.append(f"| {e['epoch']} | {lr_str} | {e['train_loss']:.4f} | {vl_str} | {dc_str} |")
            
        with open(report_file, 'w') as f:
            f.write("\n".join(lines))
        print(f"Markdown report updated at {report_path}")
    except Exception as e:
        print(f"Failed to generate report: {e}")

def main():
    args = parse_args()
    
    with open(args.config, 'r') as f:
        config = json.load(f)
        
    dataset_id = config.get("dataset_id")
    cascade_config = config.get("cascade_config", {})
    # Default to cascade dataset ID if cascade config is active
    target_dataset_id = cascade_config.get("dataset_id", dataset_id)
    
    print(f"Starting training monitor daemon for Dataset {target_dataset_id}...")
    
    # Resolve training process PID
    pid = args.train_pid
    if pid is None:
        pid = find_train_pid(target_dataset_id)
        if pid:
            print(f"Discovered active training process PID: {pid}")
            
    # Resolve log path
    log_path = args.log_file
    
    best_dice = -1.0
    best_dice_epoch = -1
    best_loss = float('inf')
    best_loss_epoch = -1
    
    while True:
        # Check running state
        running = False
        if pid is not None:
            running = is_process_running(pid)
        else:
            # Try to discover PID in loop if not provided
            pid = find_train_pid(target_dataset_id)
            if pid:
                running = True
                print(f"Discovered training PID: {pid}")
                
        # Resolve log file if not set
        if not log_path:
            discovered_log = find_latest_log(config)
            if discovered_log:
                log_path = str(discovered_log)
                print(f"Resolved training log file: {log_path}")
                
        # Parse epochs progress
        epochs = parse_log(log_path)
        
        if epochs:
            # 1. Update plot curves
            plot_curves(epochs, args.plot_output)
            
            # 2. Check early stopping and anomalies
            latest = epochs[-1]
            latest_epoch = latest["epoch"]
            latest_loss = latest["train_loss"]
            latest_val_loss = latest["val_loss"]
            latest_dice = latest["mean_dice"]
            
            # Stop on NaN/Inf loss values
            if args.stop_on_nan and (math.isnan(latest_loss) or math.isinf(latest_loss)):
                print(f"Anomaly detected: Train Loss = {latest_loss} at epoch {latest_epoch}. Triggering early stopping...")
                if pid and running:
                    kill_process(pid)
                generate_report(epochs, args.report_output, args.plot_output, False, f"Anomaly: NaN/Inf Train Loss at epoch {latest_epoch}")
                break
                
            # Track best metrics for early stopping
            for e in epochs:
                dice = e["mean_dice"]
                val_loss = e["val_loss"]
                ep = e["epoch"]
                
                if dice is not None and dice > best_dice:
                    best_dice = dice
                    best_dice_epoch = ep
                if val_loss is not None and val_loss < best_loss:
                    best_loss = val_loss
                    best_loss_epoch = ep
                    
            # Check patience validation (prioritize Dice, fall back to val loss)
            patience_triggered = False
            trigger_reason = ""
            
            if best_dice_epoch != -1:
                if latest_epoch - best_dice_epoch > args.patience:
                    patience_triggered = True
                    trigger_reason = f"Dice did not improve for {args.patience} epochs (best at epoch {best_dice_epoch})"
            elif best_loss_epoch != -1:
                if latest_epoch - best_loss_epoch > args.patience:
                    patience_triggered = True
                    trigger_reason = f"Val loss did not decrease for {args.patience} epochs (best at epoch {best_loss_epoch})"
                    
            if patience_triggered:
                print(f"Patience triggered: {trigger_reason}. Interrupting training...")
                if pid and running:
                    kill_process(pid)
                generate_report(epochs, args.report_output, args.plot_output, False, f"Early Stopped: {trigger_reason}")
                break
                
            # Update running progress report
            generate_report(epochs, args.report_output, args.plot_output, running)
            
        else:
            print("No parsed epoch logs found yet...")
            
        # Exit daemon if training process has stopped and all updates are done
        if pid is not None and not running:
            print("Training process has finished execution. Terminating monitor daemon...")
            generate_report(epochs, args.report_output, args.plot_output, False, "Completed")
            break
            
        time.sleep(args.interval)

if __name__ == '__main__':
    main()
