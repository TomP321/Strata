# Hardware we used

[Italiano](README.it.md) · [Strata](../../README.md) · [Install](../INSTALL.md) · [Optimizations](../optimizations/README.md) · [Expert map](../EXPERTS.md)

We ran **DeepSeek-V4.1-Flash-1214 Abliterated** in one session on the following machine.
The [nine model files](../INSTALL.md#put-the-files-together) take **310.99 GiB** on the NVMe drive.
The model uses both cards, system memory and the drive together.

| Part | Development machine |
| --- | --- |
| CPU | AMD Ryzen Threadripper 1920X · 12 cores, 24 threads · AVX2 |
| Memory | 128 GiB DDR4 · 2 NUMA nodes |
| Graphics | 2 × NVIDIA GeForce RTX 4060 Ti · 16 GiB each · PCIe 3.0 ×8 per card |
| Storage | 512 GB NVMe SSD |
| System | Ubuntu 24.04.3 LTS · x86-64 |
| CUDA | NVIDIA driver 580.105.08 · CUDA Toolkit 13.0.88 · `sm_89` |

We kept the stock clocks and the default 165 W power limit on each card. The power limit is a ceiling.
Use `nvidia-smi` during a request to see what the cards draw.

## What goes on each card

| At startup | CUDA 0 | CUDA 1 |
| --- | ---: | ---: |
| Main layers | 0–19 | 20–39 |
| Shared experts from Mix-256G | 20 | 20 |
| Routed experts fixed in VRAM from Mix-256G | 170 | 228 |
| All resident routed experts, including the fixed ones | 717 | 748 |
| VRAM in use after loading | 15,594 MiB | 15,586 MiB |

CUDA 0 also runs the BF16 vision tower and DSpark. The three draft blocks have numbers 40–42 in
the engine. They account for 24 of the 717 resident experts on this card. CUDA 1 runs the Q6_K output head.

The [startup report](../../engine/src/dsv41/ds4_model.cu) counted **1,465** resident routed experts
and **14,279** on the CPU side, across the main and draft blocks. All 14,279 were copied into RAM
(104.9 GB) on the two NUMA nodes. Shared experts are counted separately. The resident count leaves out
spare slots and temporary copies. It can change with the free memory at startup.

The two original MXFP8 Engram files account for 189.13 GiB on disk. Strata reads rows and their scales
as layers 1 and 14 need them. Leave room on the drive for the build, temporary files and logs.

## Check your machine

```sh
lscpu -e=CPU,CORE,SOCKET,NODE
nvidia-smi topo -m
nvidia-smi --query-gpu=index,name,memory.used,memory.total,power.limit --format=csv
df -h .
```

After the server loads, check the layer split and the line ending in `40 shared, 398 routed` in
`terminal/.state/server.log`. Run `terminal/strata check` to check the file sizes and settings before starting.

## Cold starts on one Xeon

We also [timed a full startup](../optimizations/README.md#loading-expert-weights-at-startup) on
**one Xeon E5-2680 v4** with 4 × 32 GiB of DDR4-2133, one NUMA node and two RTX 4060 Ti cards
with 16 GiB each. The nine files were on a 500 GB PNY CS1030 NVMe drive (PCIe 3.0 ×4, ext4).
We used Ubuntu 26.04.1 LTS, driver 580.196.11 and CUDA Toolkit 13.0.88.
The [Xeon guide](../XEON_E5_2680_V4.md) covers memory channels, slot wiring and CPU workers.
