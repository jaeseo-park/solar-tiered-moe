# build.ps1 - builds engine\build\sx.dll and sx_main.exe with nvcc (CUDA 13.5 from the project venv) + MSVC
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$src = $PSScriptRoot
$out = if ($env:SX_BUILD_DIR) { $env:SX_BUILD_DIR } else { Join-Path $src "build" }
New-Item -ItemType Directory -Force $out | Out-Null
$env_bat = Join-Path $root "bench\src\nvcc_env.bat"
$cuda = Join-Path $root ".venv\Lib\site-packages\nvidia\cu13"
$cxx = "/O2 /arch:AVX2 /EHsc /std:c++17 /utf-8 /wd4819 /wd4828 /DSX_BUILD /MD"
$nv = "-O3 -arch=sm_89 -use_fast_math -std=c++17 -cudart static -Xcompiler `"$cxx`""
Push-Location $out
try {
    $cmd = "`"$env_bat`" nvcc $nv -c `"$src\gpu_ops.cu`" -o gpu_ops.obj"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "nvcc gpu_ops failed" }
    $cmd = "`"$env_bat`" cl /nologo $cxx /c `"$src\engine.cpp`" `"$src\gguf.cpp`" `"$src\dio.cpp`" `"$src\cpu_ops.cpp`" /I`"$cuda\include`""
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "cl failed" }
    $cmd = "`"$env_bat`" link /nologo /DLL /OUT:sx.dll gpu_ops.obj engine.obj gguf.obj dio.obj cpu_ops.obj /LIBPATH:`"$cuda\lib\x64`" cudart_static.lib"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "link sx.dll failed" }
    $cmd = "`"$env_bat`" cl /nologo /O2 /EHsc /std:c++17 /utf-8 /wd4819 `"$src\sx_main.cpp`" `"$src\gguf.cpp`" /Fe:sx_main.exe /link sx.lib shell32.lib"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "sx_main failed" }
} finally { Pop-Location }
Write-Host "build ok: $out"
