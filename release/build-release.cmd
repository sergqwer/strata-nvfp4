@echo off
rem Builds the portable release engines (STRATA_PORTABLE=ON) with code for RTX 20, 30, 40 and 50 (sm_75, 80, 86, 89
rem and 120; tested on an RTX 5090, the others through STRATA_EMULATE_CC - docs/NVFP4.md):
rem   build-release\strata.exe          Qwen3.8-Flash-Next (the default geometry; CMake builds the one W4A4 unit for 120a)
rem   build-release-q4lite\strata.exe   Qwen4-35B-A3B (-DSTRATA_GEOMETRY=q4_lite; 120a for every unit, as measured)
rem   build-release-nano (engines\basalt\bin\basalt.exe)   Mistral 5 Nano (the vendored Basalt engine; RTX 50 only: its kernels are sm_120)
rem release/make_windows_bundle.py runs it before taking the engines, so a bundle never ships a stale exe.
rem The builds run at below-normal priority, so a build never slows an engine being measured.
setlocal
set "ROOT=%~dp0.."
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo build-release: vswhere.exe not found - install the VS 2022 Build Tools & exit /b 1)
"%VSWHERE%" -latest -products * -property installationPath > "%TEMP%\strata-vs-path.txt" || exit /b 1
set /p VS=<"%TEMP%\strata-vs-path.txt"
if not defined VS (echo build-release: no Visual Studio installation found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 || exit /b 1
rem strata-nvfp4 0.2.13: the vendored third_party/strata-ggml (upstream 0.2.x; the same llama.cpp pin 3cf03257), no llama.cpp checkout
rem configured on every run: an existing build-release\ from before takes the architecture list too
rem strata-nvfp4 0.2.15: -DSTRATA_MMQ=ON - upstream 0.2.14 builds without llama.cpp's MMQ by default; this fork keeps
rem its NVFP4 prompt path on MMQ (w4a4x2 / w4a8, the same bits as 0.2.13; docs/NVFP4.md, upstream 0.2.15)
rem nvcc --threads 0: a file's architectures in parallel (the same SASS as one after another)
set "NVCC_APPEND_FLAGS=--threads 0"
cmake -G Ninja -S "%ROOT%" -B "%ROOT%\build-release" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON ^
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON "-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;120-real" "-DSTRATA_GGML_DIR=" -DSTRATA_MMQ=ON >nul || exit /b 1
start "" /b /wait /belownormal cmake --build "%ROOT%\build-release" --target strata -j 16
if %errorlevel% neq 0 exit /b 1
rem strata-nvfp4 0.2.15-nvfp4.8: the Qwen4-35B-A3B engine (q4_lite geometry), its own folder
cmake -G Ninja -S "%ROOT%" -B "%ROOT%\build-release-q4lite" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON ^
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON -DSTRATA_GEOMETRY=q4_lite "-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;120a-real" "-DSTRATA_GGML_DIR=" -DSTRATA_MMQ=ON >nul || exit /b 1
start "" /b /wait /belownormal cmake --build "%ROOT%\build-release-q4lite" --target strata -j 16
if %errorlevel% neq 0 exit /b 1
rem strata-nvfp4 0.2.15-nvfp4.14: the Mistral 5 Nano engine, vendored from Basalt (engines\basalt, tools\vendor_basalt.py)
cmake -G Ninja -S "%ROOT%\engines\basalt" -B "%ROOT%\build-release-nano" -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=mistral5 ^
      -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF >nul || exit /b 1
start "" /b /wait /belownormal cmake --build "%ROOT%\build-release-nano" --target basalt -j 16
if %errorlevel% neq 0 exit /b 1
exit /b 0
