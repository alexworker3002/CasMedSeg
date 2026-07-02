import os
import shutil
import argparse
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Initialize workspace directories, config templates, and executable scripts.")
    parser.add_argument("--workspace", type=str, default=str(Path(__file__).parent.parent.parent.parent.parent), help="Path to workspace root.")
    return parser.parse_args()

def main():
    args = parse_args()
    workspace_dir = Path(args.workspace).resolve()
    skills_dir = workspace_dir / ".agents" / "skills"
    
    if not skills_dir.exists():
        print(f"Error: Custom agent skills directory not found at {skills_dir}")
        return
    
    # Target directories in workspace
    scripts_target_dir = workspace_dir / "scripts"
    configs_target_dir = workspace_dir / "configs"
    documents_target_dir = workspace_dir / "documents"
    
    scripts_target_dir.mkdir(exist_ok=True)
    configs_target_dir.mkdir(exist_ok=True)
    documents_target_dir.mkdir(exist_ok=True)
    
    print(f"Initializing project folders in workspace: {workspace_dir}...")
    
    # 1. Copy config template
    example_config = skills_dir / "medical_segmentation_preprocess" / "examples" / "example_config.json"
    target_config = configs_target_dir / "project_config.json"
    if example_config.exists():
        if not target_config.exists():
            shutil.copy(example_config, target_config)
            print(f"Copied config template to: {target_config}")
        else:
            print(f"Config file already exists at: {target_config}, skipping copy.")
    else:
        print(f"Warning: example_config.json template not found at {example_config}")
        
    # 2. Copy scripts from medical_segmentation_preprocess
    preprocess_scripts_dir = skills_dir / "medical_segmentation_preprocess" / "scripts"
    if preprocess_scripts_dir.exists():
        for script_file in preprocess_scripts_dir.glob("*.py"):
            dst_path = scripts_target_dir / script_file.name
            shutil.copy(script_file, dst_path)
            print(f"Copied script template: {script_file.name} -> {dst_path}")
            
    # 3. Copy scripts from multichannel_cascade_training
    cascade_scripts_dir = skills_dir / "multichannel_cascade_training" / "scripts"
    if cascade_scripts_dir.exists():
        for script_file in cascade_scripts_dir.glob("*.py"):
            dst_path = scripts_target_dir / script_file.name
            shutil.copy(script_file, dst_path)
            print(f"Copied script template: {script_file.name} -> {dst_path}")

    # 4. Copy scripts from training_monitor
    monitor_scripts_dir = skills_dir / "training_monitor" / "scripts"
    if monitor_scripts_dir.exists():
        for script_file in monitor_scripts_dir.glob("*.py"):
            dst_path = scripts_target_dir / script_file.name
            shutil.copy(script_file, dst_path)
            print(f"Copied script template: {script_file.name} -> {dst_path}")

    # 5. Copy scripts from model_evaluation_visualization
    eval_viz_scripts_dir = skills_dir / "model_evaluation_visualization" / "scripts"
    if eval_viz_scripts_dir.exists():
        for script_file in eval_viz_scripts_dir.glob("*.py"):
            dst_path = scripts_target_dir / script_file.name
            shutil.copy(script_file, dst_path)
            print(f"Copied script template: {script_file.name} -> {dst_path}")
            
    print("\nWorkspace initialization successfully completed!")
    print(f"Scripts deployed under: {scripts_target_dir}")
    print(f"Configurations deployed under: {configs_target_dir}")

if __name__ == '__main__':
    main()
