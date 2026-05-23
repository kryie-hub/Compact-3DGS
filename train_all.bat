@echo off
setlocal

REM Run from Anaconda Prompt after:
REM   conda activate gsplat
REM This script runs GPU training on two synthetic scenes: Lego and Chair.
REM Use TRAIN_ITERS=10000 for quick experiments, or 30000 for the final report.

set PYTHON=F:\Anaconda\envs\gsplat\python.exe
set DATA_ROOT=E:\Zuoye\data
set OUT_ROOT=E:\Zuoye\Compact-3DGS\output
set TRAIN_ITERS=10000

cd /d E:\Zuoye\Compact-3DGS

echo === Checking CUDA ===
%PYTHON% -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"

echo === [1/6] Baseline - Lego ===
%PYTHON% train.py -s "%DATA_ROOT%\lego" -m "%OUT_ROOT%\lego_baseline" --eval --white_background -r 2 --iterations %TRAIN_ITERS% --test_iterations %TRAIN_ITERS% --save_iterations %TRAIN_ITERS%

echo === [2/6] Baseline - Chair ===
%PYTHON% train.py -s "%DATA_ROOT%\chair" -m "%OUT_ROOT%\chair_baseline" --eval --white_background -r 2 --iterations %TRAIN_ITERS% --test_iterations %TRAIN_ITERS% --save_iterations %TRAIN_ITERS%

echo === [3/6] Adaptive Mask - Lego ===
%PYTHON% train.py -s "%DATA_ROOT%\lego" -m "%OUT_ROOT%\lego_adaptive" --eval --white_background -r 2 --iterations %TRAIN_ITERS% --test_iterations %TRAIN_ITERS% --save_iterations %TRAIN_ITERS% --adaptive_mask --ema_window 100

echo === [4/6] Adaptive Mask - Chair ===
%PYTHON% train.py -s "%DATA_ROOT%\chair" -m "%OUT_ROOT%\chair_adaptive" --eval --white_background -r 2 --iterations %TRAIN_ITERS% --test_iterations %TRAIN_ITERS% --save_iterations %TRAIN_ITERS% --adaptive_mask --ema_window 100

echo === [5/6] Adaptive Mask + Gradient Preserve - Lego ===
%PYTHON% train.py -s "%DATA_ROOT%\lego" -m "%OUT_ROOT%\lego_adaptive_preserve" --eval --white_background -r 2 --iterations %TRAIN_ITERS% --test_iterations %TRAIN_ITERS% --save_iterations %TRAIN_ITERS% --adaptive_mask --ema_window 100 --gradient_preserve --preserve_grad_quantile 0.80

echo === [6/6] Adaptive Mask + Gradient Preserve - Chair ===
%PYTHON% train.py -s "%DATA_ROOT%\chair" -m "%OUT_ROOT%\chair_adaptive_preserve" --eval --white_background -r 2 --iterations %TRAIN_ITERS% --test_iterations %TRAIN_ITERS% --save_iterations %TRAIN_ITERS% --adaptive_mask --ema_window 100 --gradient_preserve --preserve_grad_quantile 0.80

echo === Evaluate all runs ===
%PYTHON% metrics.py -m "%OUT_ROOT%\lego_baseline" "%OUT_ROOT%\chair_baseline" "%OUT_ROOT%\lego_adaptive" "%OUT_ROOT%\chair_adaptive" "%OUT_ROOT%\lego_adaptive_preserve" "%OUT_ROOT%\chair_adaptive_preserve"

echo === Done. Outputs are in %OUT_ROOT% ===
pause
