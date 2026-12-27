@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=C:\Program Files\CMake\bin;%CUDA_PATH%\bin;%PATH%"
cd /d "C:\Users\Administrator\Documents\Basalt-Ada-src\Basalt-Ada-glue"
cmake --build build-ninja --target %1
exit /b %ERRORLEVEL%
