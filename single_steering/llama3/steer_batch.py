#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import subprocess
import time
import os
import sys
import json
import time

def run_steering_experiment(layer):
    """
    Runs the steering experiment for a single layer, processing all its features.
    
    Args:
        layer: The layer number.
    
    Returns:
        bool: Whether the execution was successful.
    """
    cmd = [
        sys.executable,
        "steer_para.py",
        "--layer", str(layer)
    ]
    
    print(f"Starting execution of all features for layer {layer}")
    start_time = time.time()
    
    try:
        # Use subprocess.run to wait for command completion
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        # Print output
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print("Error output:", result.stderr)
        
        elapsed_time = time.time() - start_time
        print(f"Execution completed: Layer {layer}, Time elapsed: {elapsed_time:.2f} seconds")
        
        if result.returncode == 0:
            print(f"✓ Successfully completed: All features for layer {layer}")
            return True
        else:
            print(f"✗✗ Execution failed: Layer {layer}, Return code: {result.returncode}")
            return False
            
    except Exception as e:
        print(f"✗✗ Unknown error: Layer {layer}, Error: {e}")
        return False

def main():
    """Main function: Batch executes experiments layer by layer."""
    
    success_count = 0
    failed_layers = []
    feature_dict = {}
    with open('feature_list/mutual_list.json', 'r', encoding='utf-8') as fp:
        feature_dict = json.load(fp)
    layers = list(feature_dict.keys())
    # Execute experiments layer by layer
    for i, layer in enumerate(layers, 1):
        print(f"\nExecution progress: {i}/{len(layers)}")
        
        # Execute all features for this layer
        success = run_steering_experiment(layer)
        
        if success:
            success_count += 1
        else:
            failed_layers.append(layer)
    
    # Output summary information
    print("\n" + "=" * 50)
    print("Batch execution completed!")
    print(f"Successful layers: {success_count}/{len(layers)}")
    print(f"Failed layers: {len(failed_layers)}/{len(layers)}")
    
    if failed_layers:
        print("Failed layers:")
        for layer in failed_layers:
            print(f"  Layer {layer}")

if __name__ == "__main__":
    main()
# nohup python -u steer_batch.py  >> steer_batch.out 2>&1 &