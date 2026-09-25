"""
Export PyTorch PPO Policy Weights to C Header for ESP32 Firmware
Exports weights and biases as const float arrays in flash memory.
Usage:
  python train/export_policy_c.py --checkpoint checkpoints/walking/model_best.pt --output firmware/policy_weights.h
"""

import os
import sys
import argparse
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Export PyTorch Policy to C Header")
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(BASE_DIR, "checkpoints", "walking", "model_best.pt"),
                        help="Path to trained policy .pt checkpoint")
    parser.add_argument("--output", type=str,
                        default=os.path.join(BASE_DIR, "firmware", "policy_weights.h"),
                        help="Path to output .h file")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.checkpoint):
        print(f"[!] Checkpoint not found: {args.checkpoint}")
        return

    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    print(f"[*] Loaded checkpoint from {args.checkpoint}")

    # Extract actor weights
    # actor_mean.0 = Linear(input_dim, 256)
    # actor_mean.2 = Linear(256, 256)
    # actor_mean.4 = Linear(256, output_dim)
    w1 = state_dict["actor_mean.0.weight"].numpy() # Shape: (256, input_dim)
    b1 = state_dict["actor_mean.0.bias"].numpy()   # Shape: (256,)
    w2 = state_dict["actor_mean.2.weight"].numpy() # Shape: (256, 256)
    b2 = state_dict["actor_mean.2.bias"].numpy()   # Shape: (256,)
    w3 = state_dict["actor_mean.4.weight"].numpy() # Shape: (output_dim, 256)
    b3 = state_dict["actor_mean.4.bias"].numpy()   # Shape: (output_dim,)

    hidden_dim, input_dim = w1.shape
    output_dim = w3.shape[0]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    with open(args.output, "w") as f:
        f.write("/* Auto-generated PPO Policy Weights for UBTech Alpha 1S ESP32 Firmware */\n")
        f.write("#pragma once\n\n")
        f.write(f"#define POLICY_INPUT_DIM   {input_dim}\n")
        f.write(f"#define POLICY_HIDDEN_DIM  {hidden_dim}\n")
        f.write(f"#define POLICY_OUTPUT_DIM  {output_dim}\n\n")

        def write_2d_array(name, arr):
            rows, cols = arr.shape
            f.write(f"static const float {name}[{rows}][{cols}] = {{\n")
            for r in range(rows):
                f.write("  { " + ", ".join([f"{v:.7f}f" for v in arr[r]]) + " },\n")
            f.write("};\n\n")

        def write_1d_array(name, arr):
            size = arr.shape[0]
            f.write(f"static const float {name}[{size}] = {{\n")
            f.write("  " + ", ".join([f"{v:.7f}f" for v in arr]) + "\n")
            f.write("};\n\n")

        write_2d_array("policy_w1", w1)
        write_1d_array("policy_b1", b1)
        write_2d_array("policy_w2", w2)
        write_1d_array("policy_b2", b2)
        write_2d_array("policy_w3", w3)
        write_1d_array("policy_b3", b3)

    print(f"[*] Successfully exported policy weights to: {args.output}")
    print(f"    Architecture: Input({input_dim}) -> Hidden({hidden_dim}) -> Hidden({hidden_dim}) -> Output({output_dim})")
    print(f"    Total Parameters: {w1.size + b1.size + w2.size + b2.size + w3.size + b3.size:,} floats")


if __name__ == "__main__":
    main()
