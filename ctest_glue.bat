@echo off
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=C:\Program Files\CMake\bin;%CUDA_PATH%\bin;%PATH%"
cd /d "C:\Users\Administrator\Documents\Basalt-Ada-src\Basalt-Ada-glue"
ctest --test-dir build-ninja -C Release -R "moe_ffn_parity|router|qsa|dflash2|conversation|checkpoint|store" --output-on-failure
exit /b %ERRORLEVEL%
