#!/usr/bin/env python3
import os
import sys
import torch
import torch.multiprocessing as mp


def occupy(gpu_id: int) -> None:
    torch.cuda.set_device(gpu_id)
    dev = torch.device("cuda", gpu_id)

    total = torch.cuda.get_device_properties(gpu_id).total_memory
    n = int((total * 0.9) // (4 * 4096 * 4096))
    blocks = [torch.randn(4096, 4096, device=dev) for _ in range(max(n, 1))]
    a = blocks[0]
    b = torch.randn(4096, 4096, device=dev)

    step = 0
    while True:  # run until killed
        for _ in range(10):
            out = a @ b
            out.sum()
        # Cycle through blocks so memory stays hot
        a, blocks[step % len(blocks)] = blocks[step % len(blocks)], a
        step += 1


def main():
    ngpu = torch.cuda.device_count()
    if ngpu == 0:
        sys.exit("No GPUs visible — check your Slurm allocation (srun/gres).")
    print(f"Occupying {ngpu} GPU(s). Ctrl-C to stop.", flush=True)
    mp.spawn(occupy, args=(), nprocs=ngpu, join=True)


if __name__ == "__main__":
    main()
