#!/bin/bash
set -euo pipefail

# Parameter sweep runner.
# Explicitly enumerates 20 candidate configurations so we can correlate
# metrics with individual parameter choices.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${PROJECT_ROOT}/results"
LOG_FILE="${RESULTS_DIR}/param_sweep.log"
mkdir -p "${RESULTS_DIR}"

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }

# 建議：先把原本 CONFIGS 拿掉，只留這 100 組做 sweep
CONFIGS=(
  "name=g01_auto,iter_max=6,min_delta=2,gap=0.09,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=5,heavy_conf=0.47,heavy_add=3,heavy_align=3.2,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=25,margin=0.10"
  "name=g02_auto,iter_max=6,min_delta=3,gap=0.10,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.50,medium_frames=5,heavy_conf=0.45,heavy_add=2,heavy_align=3.0,combo_conf=0.60,combo_min=2,combo_delta=0,combo_var=25,margin=0.10"
  "name=g03_auto,iter_max=6,min_delta=4,gap=0.11,pos_scale=1.5,pix_jump=0.20,conf=0.56,medium_conf=0.50,medium_frames=5,heavy_conf=0.45,heavy_add=2,heavy_align=3.2,combo_conf=0.60,combo_min=3,combo_delta=0,combo_var=30,margin=0.10"
  "name=g04_auto,iter_max=6,min_delta=2,gap=0.08,pos_scale=1.7,pix_jump=0.18,conf=0.58,medium_conf=0.52,medium_frames=5,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.63,combo_min=2,combo_delta=1,combo_var=30,margin=0.12"
  "name=g05_auto,iter_max=6,min_delta=3,gap=0.09,pos_scale=1.7,pix_jump=0.18,conf=0.58,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.63,combo_min=3,combo_delta=1,combo_var=30,margin=0.12"
  "name=g06_auto,iter_max=6,min_delta=3,gap=0.10,pos_scale=1.5,pix_jump=0.16,conf=0.55,medium_conf=0.50,medium_frames=5,heavy_conf=0.45,heavy_add=2,heavy_align=3.0,combo_conf=0.60,combo_min=2,combo_delta=0,combo_var=20,margin=0.08"
  "name=g07_auto,iter_max=6,min_delta=4,gap=0.10,pos_scale=1.8,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=6,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=2,combo_delta=1,combo_var=30,margin=0.12"
  "name=g08_auto,iter_max=6,min_delta=2,gap=0.11,pos_scale=1.8,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=6,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=1,combo_var=35,margin=0.12"
  "name=g09_auto,iter_max=6,min_delta=3,gap=0.12,pos_scale=1.5,pix_jump=0.22,conf=0.55,medium_conf=0.50,medium_frames=5,heavy_conf=0.45,heavy_add=3,heavy_align=3.5,combo_conf=0.60,combo_min=2,combo_delta=1,combo_var=20,margin=0.10"
  "name=g10_auto,iter_max=6,min_delta=4,gap=0.08,pos_scale=2.0,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=6,heavy_conf=0.48,heavy_add=3,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=35,margin=0.14"

  "name=g11_auto,iter_max=7,min_delta=2,gap=0.09,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.2,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=25,margin=0.10"
  "name=g12_auto,iter_max=7,min_delta=3,gap=0.10,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=3,combo_delta=1,combo_var=30,margin=0.10"
  "name=g13_auto,iter_max=7,min_delta=3,gap=0.11,pos_scale=1.5,pix_jump=0.20,conf=0.56,medium_conf=0.50,medium_frames=6,heavy_conf=0.47,heavy_add=2,heavy_align=3.5,combo_conf=0.60,combo_min=3,combo_delta=0,combo_var=40,margin=0.10"
  "name=g14_auto,iter_max=7,min_delta=4,gap=0.11,pos_scale=1.6,pix_jump=0.20,conf=0.58,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=30,margin=0.14"
  "name=g15_auto,iter_max=7,min_delta=2,gap=0.08,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=6,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.68,combo_min=2,combo_delta=2,combo_var=25,margin=0.12"
  "name=g16_auto,iter_max=7,min_delta=3,gap=0.08,pos_scale=1.8,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.68,combo_min=3,combo_delta=2,combo_var=25,margin=0.14"
  "name=g17_auto,iter_max=7,min_delta=2,gap=0.11,pos_scale=1.5,pix_jump=0.16,conf=0.55,medium_conf=0.50,medium_frames=6,heavy_conf=0.45,heavy_add=2,heavy_align=3.2,combo_conf=0.60,combo_min=2,combo_delta=1,combo_var=20,margin=0.08"
  "name=g18_auto,iter_max=7,min_delta=4,gap=0.12,pos_scale=1.5,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=6,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.62,combo_min=2,combo_delta=0,combo_var=50,margin=0.10"
  "name=g19_auto,iter_max=7,min_delta=4,gap=0.08,pos_scale=1.6,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=6,heavy_conf=0.48,heavy_add=3,heavy_align=3.5,combo_conf=0.68,combo_min=4,combo_delta=2,combo_var=30,margin=0.10"
  "name=g20_auto,iter_max=7,min_delta=2,gap=0.10,pos_scale=1.8,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.63,combo_min=2,combo_delta=1,combo_var=40,margin=0.12"

  "name=g21_auto,iter_max=8,min_delta=2,gap=0.09,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.2,combo_conf=0.62,combo_min=3,combo_delta=1,combo_var=25,margin=0.10"
  "name=g22_auto,iter_max=8,min_delta=3,gap=0.10,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.63,combo_min=3,combo_delta=1,combo_var=30,margin=0.11"
  "name=g23_auto,iter_max=8,min_delta=3,gap=0.08,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=35,margin=0.12"
  "name=g24_auto,iter_max=8,min_delta=4,gap=0.11,pos_scale=1.7,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.62,combo_min=3,combo_delta=1,combo_var=20,margin=0.12"
  "name=g25_auto,iter_max=8,min_delta=2,gap=0.10,pos_scale=1.6,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=50,margin=0.10"
  "name=g26_auto,iter_max=8,min_delta=3,gap=0.09,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=30,margin=0.12"
  "name=g27_auto,iter_max=8,min_delta=3,gap=0.09,pos_scale=1.6,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=3,combo_var=45,margin=0.16"
  "name=g28_auto,iter_max=8,min_delta=2,gap=0.08,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=0,combo_var=35,margin=0.16"
  "name=g29_auto,iter_max=8,min_delta=4,gap=0.12,pos_scale=1.5,pix_jump=0.22,conf=0.58,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.8,combo_conf=0.60,combo_min=2,combo_delta=1,combo_var=25,margin=0.10"
  "name=g30_auto,iter_max=8,min_delta=2,gap=0.11,pos_scale=1.8,pix_jump=0.22,conf=0.62,medium_conf=0.56,medium_frames=7,heavy_conf=0.49,heavy_add=4,heavy_align=4.3,combo_conf=0.68,combo_min=3,combo_delta=2,combo_var=40,margin=0.14"

  "name=g31_auto,iter_max=9,min_delta=2,gap=0.09,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.2,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=25,margin=0.10"
  "name=g32_auto,iter_max=9,min_delta=3,gap=0.10,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=3,combo_delta=1,combo_var=25,margin=0.11"
  "name=g33_auto,iter_max=9,min_delta=3,gap=0.08,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=30,margin=0.12"
  "name=g34_auto,iter_max=9,min_delta=4,gap=0.11,pos_scale=1.7,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=3.8,combo_conf=0.62,combo_min=3,combo_delta=2,combo_var=30,margin=0.12"
  "name=g35_auto,iter_max=9,min_delta=2,gap=0.10,pos_scale=1.6,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=3.5,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=30,margin=0.10"
  "name=g36_auto,iter_max=9,min_delta=3,gap=0.09,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=45,margin=0.12"
  "name=g37_auto,iter_max=9,min_delta=3,gap=0.09,pos_scale=1.8,pix_jump=0.20,conf=0.62,medium_conf=0.56,medium_frames=7,heavy_conf=0.49,heavy_add=4,heavy_align=4.0,combo_conf=0.68,combo_min=3,combo_delta=3,combo_var=45,margin=0.16"
  "name=g38_auto,iter_max=9,min_delta=2,gap=0.08,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=3,combo_var=40,margin=0.16"
  "name=g39_auto,iter_max=9,min_delta=4,gap=0.12,pos_scale=1.5,pix_jump=0.22,conf=0.58,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.8,combo_conf=0.60,combo_min=2,combo_delta=1,combo_var=25,margin=0.10"
  "name=g40_auto,iter_max=9,min_delta=3,gap=0.11,pos_scale=1.8,pix_jump=0.22,conf=0.62,medium_conf=0.56,medium_frames=7,heavy_conf=0.49,heavy_add=4,heavy_align=4.3,combo_conf=0.68,combo_min=3,combo_delta=3,combo_var=40,margin=0.14"

  "name=g41_auto,iter_max=10,min_delta=2,gap=0.09,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.2,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=25,margin=0.10"
  "name=g42_auto,iter_max=10,min_delta=3,gap=0.10,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=3,combo_delta=1,combo_var=25,margin=0.11"
  "name=g43_auto,iter_max=10,min_delta=3,gap=0.08,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=30,margin=0.12"
  "name=g44_auto,iter_max=10,min_delta=4,gap=0.11,pos_scale=1.7,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=35,margin=0.12"
  "name=g45_auto,iter_max=10,min_delta=2,gap=0.10,pos_scale=1.6,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=8,heavy_conf=0.48,heavy_add=4,heavy_align=3.8,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=30,margin=0.10"
  "name=g46_auto,iter_max=10,min_delta=3,gap=0.09,pos_scale=1.7,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=8,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=45,margin=0.12"
  "name=g47_auto,iter_max=10,min_delta=3,gap=0.09,pos_scale=1.8,pix_jump=0.20,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.3,combo_conf=0.68,combo_min=3,combo_delta=3,combo_var=45,margin=0.16"
  "name=g48_auto,iter_max=10,min_delta=2,gap=0.08,pos_scale=1.7,pix_jump=0.18,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.3,combo_conf=0.68,combo_min=3,combo_delta=3,combo_var=40,margin=0.16"
  "name=g49_auto,iter_max=10,min_delta=4,gap=0.12,pos_scale=1.5,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=25,margin=0.10"
  "name=g50_auto,iter_max=10,min_delta=3,gap=0.11,pos_scale=1.8,pix_jump=0.22,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.5,combo_conf=0.68,combo_min=3,combo_delta=3,combo_var=50,margin=0.14"

  # 下面 51–100 給更多偏「重」的 heavy / combo 掃描
  "name=g51_auto,iter_max=7,min_delta=2,gap=0.09,pos_scale=2.0,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=40,margin=0.12"
  "name=g52_auto,iter_max=7,min_delta=3,gap=0.10,pos_scale=2.0,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.68,combo_min=3,combo_delta=3,combo_var=45,margin=0.14"
  "name=g53_auto,iter_max=8,min_delta=2,gap=0.09,pos_scale=2.0,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.3,combo_conf=0.65,combo_min=3,combo_delta=3,combo_var=45,margin=0.14"
  "name=g54_auto,iter_max=8,min_delta=3,gap=0.10,pos_scale=2.0,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.3,combo_conf=0.68,combo_min=3,combo_delta=3,combo_var=50,margin=0.16"
  "name=g55_auto,iter_max=9,min_delta=2,gap=0.09,pos_scale=2.0,pix_jump=0.20,conf=0.62,medium_conf=0.56,medium_frames=7,heavy_conf=0.49,heavy_add=4,heavy_align=4.3,combo_conf=0.68,combo_min=3,combo_delta=3,combo_var=45,margin=0.14"
  "name=g56_auto,iter_max=9,min_delta=3,gap=0.10,pos_scale=2.0,pix_jump=0.22,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.5,combo_conf=0.68,combo_min=4,combo_delta=3,combo_var=50,margin=0.16"
  "name=g57_auto,iter_max=10,min_delta=2,gap=0.09,pos_scale=2.0,pix_jump=0.20,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.5,combo_conf=0.68,combo_min=4,combo_delta=3,combo_var=50,margin=0.16"
  "name=g58_auto,iter_max=10,min_delta=3,gap=0.10,pos_scale=2.0,pix_jump=0.22,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.5,combo_conf=0.68,combo_min=4,combo_delta=3,combo_var=45,margin=0.18"
  "name=g59_auto,iter_max=8,min_delta=3,gap=0.11,pos_scale=1.9,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.3,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=40,margin=0.14"
  "name=g60_auto,iter_max=9,min_delta=3,gap=0.11,pos_scale=1.9,pix_jump=0.22,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.5,combo_conf=0.68,combo_min=4,combo_delta=3,combo_var=45,margin=0.14"

  "name=g61_auto,iter_max=6,min_delta=2,gap=0.08,pos_scale=1.5,pix_jump=0.16,conf=0.55,medium_conf=0.50,medium_frames=5,heavy_conf=0.45,heavy_add=2,heavy_align=3.0,combo_conf=0.60,combo_min=2,combo_delta=0,combo_var=20,margin=0.05"
  "name=g62_auto,iter_max=6,min_delta=3,gap=0.09,pos_scale=1.5,pix_jump=0.16,conf=0.55,medium_conf=0.50,medium_frames=5,heavy_conf=0.45,heavy_add=2,heavy_align=3.2,combo_conf=0.60,combo_min=2,combo_delta=0,combo_var=25,margin=0.08"
  "name=g63_auto,iter_max=7,min_delta=3,gap=0.09,pos_scale=1.5,pix_jump=0.18,conf=0.56,medium_conf=0.50,medium_frames=6,heavy_conf=0.46,heavy_add=2,heavy_align=3.2,combo_conf=0.60,combo_min=2,combo_delta=1,combo_var=25,margin=0.08"
  "name=g64_auto,iter_max=7,min_delta=3,gap=0.10,pos_scale=1.5,pix_jump=0.18,conf=0.56,medium_conf=0.50,medium_frames=6,heavy_conf=0.46,heavy_add=2,heavy_align=3.2,combo_conf=0.60,combo_min=3,combo_delta=1,combo_var=30,margin=0.10"
  "name=g65_auto,iter_max=8,min_delta=3,gap=0.09,pos_scale=1.5,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=3,combo_delta=1,combo_var=25,margin=0.10"
  "name=g66_auto,iter_max=8,min_delta=3,gap=0.10,pos_scale=1.5,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=3,combo_delta=2,combo_var=30,margin=0.12"
  "name=g67_auto,iter_max=9,min_delta=3,gap=0.09,pos_scale=1.5,pix_jump=0.18,conf=0.58,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.63,combo_min=3,combo_delta=2,combo_var=30,margin=0.12"
  "name=g68_auto,iter_max=9,min_delta=3,gap=0.10,pos_scale=1.5,pix_jump=0.18,conf=0.58,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.63,combo_min=3,combo_delta=2,combo_var=35,margin=0.14"
  "name=g69_auto,iter_max=10,min_delta=3,gap=0.09,pos_scale=1.5,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=35,margin=0.12"
  "name=g70_auto,iter_max=10,min_delta=3,gap=0.10,pos_scale=1.5,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=3,combo_var=40,margin=0.14"

  "name=g71_auto,iter_max=7,min_delta=2,gap=0.11,pos_scale=1.6,pix_jump=0.20,conf=0.58,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.63,combo_min=2,combo_delta=1,combo_var=25,margin=0.12"
  "name=g72_auto,iter_max=8,min_delta=2,gap=0.11,pos_scale=1.6,pix_jump=0.20,conf=0.58,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.8,combo_conf=0.63,combo_min=3,combo_delta=2,combo_var=30,margin=0.12"
  "name=g73_auto,iter_max=9,min_delta=2,gap=0.11,pos_scale=1.6,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=35,margin=0.14"
  "name=g74_auto,iter_max=10,min_delta=2,gap=0.11,pos_scale=1.6,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=8,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=3,combo_var=40,margin=0.14"
  "name=g75_auto,iter_max=8,min_delta=4,gap=0.12,pos_scale=1.6,pix_jump=0.22,conf=0.57,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.8,combo_conf=0.62,combo_min=3,combo_delta=1,combo_var=25,margin=0.12"
  "name=g76_auto,iter_max=9,min_delta=4,gap=0.12,pos_scale=1.6,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=30,margin=0.14"
  "name=g77_auto,iter_max=10,min_delta=4,gap=0.12,pos_scale=1.6,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=8,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=3,combo_var=35,margin=0.14"
  "name=g78_auto,iter_max=8,min_delta=2,gap=0.12,pos_scale=1.6,pix_jump=0.22,conf=0.57,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.8,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=25,margin=0.12"
  "name=g79_auto,iter_max=9,min_delta=2,gap=0.12,pos_scale=1.6,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=2,combo_delta=2,combo_var=30,margin=0.14"
  "name=g80_auto,iter_max=10,min_delta=2,gap=0.12,pos_scale=1.6,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=8,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=2,combo_delta=3,combo_var=35,margin=0.14"

  "name=g81_auto,iter_max=6,min_delta=3,gap=0.09,pos_scale=1.8,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=5,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=2,combo_delta=1,combo_var=25,margin=0.10"
  "name=g82_auto,iter_max=7,min_delta=3,gap=0.09,pos_scale=1.8,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=3,combo_delta=1,combo_var=30,margin=0.10"
  "name=g83_auto,iter_max=8,min_delta=3,gap=0.09,pos_scale=1.8,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=30,margin=0.12"
  "name=g84_auto,iter_max=9,min_delta=3,gap=0.09,pos_scale=1.8,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=35,margin=0.14"
  "name=g85_auto,iter_max=10,min_delta=3,gap=0.09,pos_scale=1.8,pix_jump=0.18,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=3,heavy_align=4.0,combo_conf=0.68,combo_min=3,combo_delta=2,combo_var=40,margin=0.14"
  "name=g86_auto,iter_max=6,min_delta=4,gap=0.10,pos_scale=1.6,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=5,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=4,combo_delta=0,combo_var=30,margin=0.16"
  "name=g87_auto,iter_max=8,min_delta=3,gap=0.08,pos_scale=2.0,pix_jump=0.18,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=2,combo_delta=2,combo_var=40,margin=0.10"
  "name=g88_auto,iter_max=9,min_delta=4,gap=0.12,pos_scale=2.0,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.65,combo_min=3,combo_delta=2,combo_var=20,margin=0.10"
  "name=g89_auto,iter_max=7,min_delta=4,gap=0.11,pos_scale=1.5,pix_jump=0.20,conf=0.58,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.68,combo_min=3,combo_delta=1,combo_var=30,margin=0.12"
  "name=g90_auto,iter_max=8,min_delta=4,gap=0.12,pos_scale=1.5,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=3,combo_delta=3,combo_var=35,margin=0.16"

  "name=g91_auto,iter_max=9,min_delta=3,gap=0.10,pos_scale=1.6,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.68,combo_min=4,combo_delta=2,combo_var=20,margin=0.10"
  "name=g92_auto,iter_max=9,min_delta=4,gap=0.08,pos_scale=1.5,pix_jump=0.18,conf=0.58,medium_conf=0.52,medium_frames=7,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.63,combo_min=2,combo_delta=3,combo_var=45,margin=0.14"
  "name=g93_auto,iter_max=7,min_delta=2,gap=0.11,pos_scale=2.0,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=4,heavy_align=4.0,combo_conf=0.68,combo_min=2,combo_delta=2,combo_var=40,margin=0.14"
  "name=g94_auto,iter_max=10,min_delta=3,gap=0.11,pos_scale=1.7,pix_jump=0.20,conf=0.60,medium_conf=0.54,medium_frames=8,heavy_conf=0.48,heavy_add=4,heavy_align=4.3,combo_conf=0.65,combo_min=2,combo_delta=3,combo_var=50,margin=0.08"
  "name=g95_auto,iter_max=7,min_delta=3,gap=0.12,pos_scale=1.8,pix_jump=0.22,conf=0.60,medium_conf=0.54,medium_frames=7,heavy_conf=0.48,heavy_add=3,heavy_align=3.8,combo_conf=0.65,combo_min=2,combo_delta=0,combo_var=40,margin=0.16"
  "name=g96_auto,iter_max=7,min_delta=3,gap=0.10,pos_scale=1.6,pix_jump=0.18,conf=0.58,medium_conf=0.52,medium_frames=6,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=4,combo_delta=0,combo_var=25,margin=0.18"
  "name=g97_auto,iter_max=9,min_delta=3,gap=0.12,pos_scale=2.0,pix_jump=0.22,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.3,combo_conf=0.68,combo_min=4,combo_delta=2,combo_var=50,margin=0.12"
  "name=g98_auto,iter_max=10,min_delta=2,gap=0.10,pos_scale=2.0,pix_jump=0.20,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.3,combo_conf=0.65,combo_min=2,combo_delta=0,combo_var=40,margin=0.16"
  "name=g99_auto,iter_max=10,min_delta=3,gap=0.11,pos_scale=2.0,pix_jump=0.22,conf=0.62,medium_conf=0.56,medium_frames=8,heavy_conf=0.49,heavy_add=4,heavy_align=4.5,combo_conf=0.68,combo_min=4,combo_delta=1,combo_var=20,margin=0.14"
  "name=g100_auto,iter_max=6,min_delta=3,gap=0.08,pos_scale=2.0,pix_jump=0.18,conf=0.57,medium_conf=0.52,medium_frames=5,heavy_conf=0.47,heavy_add=3,heavy_align=3.5,combo_conf=0.62,combo_min=3,combo_delta=2,combo_var=30,margin=0.14"
)


echo "==== Parameter sweep started $(timestamp) ====" | tee -a "${LOG_FILE}"

run_idx=0
for cfg in "${CONFIGS[@]}"; do
  run_idx=$((run_idx + 1))

  declare -A params=(
    [name]="cfg${run_idx}"
    [iter_max]=6
    [min_delta]=2
    [gap]=0.10
    [pos_scale]=1.5
    [pix_jump]=0.18
    [conf]=0.55
    [medium_conf]=0.50
    [medium_frames]=5
    [heavy_conf]=0.45
    [heavy_add]=2
    [heavy_align]=3.0
    [combo_conf]=0.60
    [combo_min]=2
    [combo_delta]=0
    [combo_var]=20
    [margin]=0.10
  )

  IFS=',' read -ra pairs <<< "${cfg}"
  for pair in "${pairs[@]}"; do
    key=${pair%%=*}
    value=${pair#*=}
    params["$key"]=$value
  done

  name="${params[name]}"
  iter_max="${params[iter_max]}"
  min_delta="${params[min_delta]}"
  gap="${params[gap]}"
  pos_scale="${params[pos_scale]}"
  pix_jump="${params[pix_jump]}"
  conf_thr="${params[conf]}"
  medium_conf="${params[medium_conf]}"
  medium_frames="${params[medium_frames]}"
  heavy_conf="${params[heavy_conf]}"
  heavy_add="${params[heavy_add]}"
  heavy_align="${params[heavy_align]}"
  combo_conf="${params[combo_conf]}"
  combo_min="${params[combo_min]}"
  combo_delta="${params[combo_delta]}"
  combo_var="${params[combo_var]}"
  multi_margin="${params[margin]}"

  if (( iter_max - min_delta < 2 )); then
    min_selected=2
  else
    min_selected=$((iter_max - min_delta))
  fi

  pos_jump=$(python3 -c "gap=${gap}; scale=${pos_scale}; import math; print('{:.3f}'.format(min(gap * scale, 0.35)))")

  export HW4_INTERP_ITER_MAX="${iter_max}"
  export HW4_INTERP_MIN_SELECTED="${min_selected}"
  export HW4_INTERP_PAIRWISE_CHAIN=0
  export HW4_INTERP_GAP_THRESHOLD="${gap}"
  export HW4_INTERP_POS_JUMP_MAX="${pos_jump}"
  export HW4_INTERP_PIXEL_JUMP_MAX="${pix_jump}"
  export HW4_INTERP_CONF_THRESHOLD="${conf_thr}"
  export HW4_INTERP_MEDIUM_CONF_THRESHOLD="${medium_conf}"
  export HW4_INTERP_MEDIUM_FRAME_COUNT="${medium_frames}"
  export HW4_INTERP_HEAVY_CONF_THRESHOLD="${heavy_conf}"
  export HW4_INTERP_HEAVY_ITER_MAX=$((iter_max + heavy_add))
  export HW4_INTERP_HEAVY_ALIGN_MULT="${heavy_align}"
  export HW4_INTERP_COMBO_CONF_THRESHOLD="${combo_conf}"
  export HW4_INTERP_COMBO_MIN_FRAMES="${combo_min}"
  export HW4_INTERP_COMBO_MAX_FRAMES=$((iter_max + combo_delta))
  export HW4_INTERP_COMBO_MAX_VARIANTS="${combo_var}"
  export HW4_INTERP_MULTI_CONF_MARGIN="${multi_margin}"

  RUN_TAG="run${run_idx}_${name}"
  RUN_LOG="${RESULTS_DIR}/sweep_${RUN_TAG}.log"

  echo "---- ${RUN_TAG} ----" | tee -a "${LOG_FILE}"
  echo "[INFO] $(timestamp) Starting ${RUN_TAG}" | tee -a "${LOG_FILE}"

  if ! bash "${PROJECT_ROOT}/hw4_1_2.sh" > "${RUN_LOG}" 2>&1; then
    echo "[WARN] ${RUN_TAG} failed. Check ${RUN_LOG}" | tee -a "${LOG_FILE}"
    continue
  fi

  METRIC_LOG=$(bash "${PROJECT_ROOT}/scripts/dust3r/public/run_check_metrics.sh" 2>&1)
  summary=$(echo "${METRIC_LOG}" | awk '/Rotation Errors/{show=1} show && NF==0 {show=0} show')

  {
    echo "[RESULT] ${RUN_TAG}"
    echo "${summary:-"(no summary captured)"}"
    echo
  } | tee -a "${LOG_FILE}"

  echo "[INFO] $(timestamp) Finished ${RUN_TAG}" | tee -a "${LOG_FILE}"
done

echo "==== Parameter sweep finished $(timestamp) ====" | tee -a "${LOG_FILE}"
