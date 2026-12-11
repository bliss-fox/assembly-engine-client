<#
.SYNOPSIS
    Reproducible Windows Native Build & Packaging Script for Assembly Engine Client.
    Builds:
      1. C++20 `native/asm_kernel` -> `asm_kernel.pyd` (CMake + Ninja + MSVC 2022 + vcpkg, dynamic LGPL-2.1 OCCT)
      2. React + Three.js production bundle (`apps/desktop/dist`)
      3. Tauri v2 Windows desktop executable & MSI/NSIS installer (`apps/desktop/src-tauri/target/release`)

.EXAMPLE
    .\scripts\build_native.ps1 -BuildKernel -BuildDesktop
    .\scripts\build_native.ps1 -BuildDesktop -VcpkgRoot "C:\vcpkg"
#>
param(
    [switch]$BuildKernel,
    [switch]$BuildDesktop,
    [string]$VcpkgRoot = $env:VCPKG_ROOT,
    [switch]$EnableOcct,
    [switch]$EnableEigen,
    [switch]$EnableOndsel,
    [switch]$EnableCoal,
    [switch]$EnableChrono,
    [string]$StagePythonRuntime = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

if (-not $BuildKernel -and -not $BuildDesktop) {
    $BuildKernel = $true
    $BuildDesktop = $true
}

if ($BuildKernel) {
    Write-Host "=== [1/2] Building C++20 Native Kernel (native/asm_kernel) ===" -ForegroundColor Cyan
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        throw "CMake not found in PATH. Install Visual Studio 2022 Build Tools (Desktop C++) + CMake + Ninja."
    }
    $BuildDir = Join-Path $RepoRoot "build\asm_kernel"
    $PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

    $CMakeArgs = @(
        "-S", (Join-Path $RepoRoot "native\asm_kernel"),
        "-B", $BuildDir,
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DPython_EXECUTABLE=$PyExe",
        "-DASM_KERNEL_WITH_OCCT=$(if ($EnableOcct -or $VcpkgRoot) {'ON'} else {'OFF'})",
        "-DASM_KERNEL_WITH_EIGEN=$(if ($EnableEigen -or $VcpkgRoot) {'ON'} else {'OFF'})",
        "-DASM_KERNEL_WITH_ONDSEL=$(if ($EnableOndsel) {'ON'} else {'OFF'})",
        "-DASM_KERNEL_WITH_COAL=$(if ($EnableCoal) {'ON'} else {'OFF'})",
        "-DASM_KERNEL_WITH_CHRONO=$(if ($EnableChrono) {'ON'} else {'OFF'})"
    )
    if ($VcpkgRoot) {
        $Toolchain = Join-Path $VcpkgRoot "scripts\buildsystems\vcpkg.cmake"
        if (Test-Path $Toolchain) {
            $CMakeArgs += "-DCMAKE_TOOLCHAIN_FILE=$Toolchain"
        }
    }

    & cmake @CMakeArgs
    & cmake --build $BuildDir --config Release
    & cmake --install $BuildDir --prefix $RepoRoot
    Write-Host "Native asm_kernel.pyd built & installed to packages/engine/src." -ForegroundColor Green
}

if ($BuildDesktop) {
    Write-Host "=== [2/2] Building Frontend & Tauri v2 Desktop Release ===" -ForegroundColor Cyan
    $DesktopDir = Join-Path $RepoRoot "apps\desktop"
    $ResDir = Join-Path $DesktopDir "src-tauri\resources"
    $EngineResDir = Join-Path $ResDir "engine"
    if (Test-Path $EngineResDir) {
        Remove-Item -Recurse -Force $EngineResDir
    }
    New-Item -ItemType Directory -Force -Path $EngineResDir | Out-Null
    Copy-Item -Recurse -Force (Join-Path $RepoRoot "packages\engine\src\assembly_engine") $EngineResDir
    Get-ChildItem -Path $EngineResDir -Directory -Recurse -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
    $PydFile = Get-ChildItem (Join-Path $RepoRoot "packages\engine\src") -Filter "asm_kernel*.pyd" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($PydFile) {
        Copy-Item -Force $PydFile.FullName $EngineResDir
    }
    if ($StagePythonRuntime -and (Test-Path $StagePythonRuntime)) {
        Write-Host "Staging embedded Python runtime from $StagePythonRuntime -> $ResDir\runtime\python" -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path (Join-Path $ResDir "runtime") | Out-Null
        Copy-Item -Recurse -Force $StagePythonRuntime (Join-Path $ResDir "runtime\python")
    }
    Push-Location $DesktopDir
    try {
        & npm run build
        if (Get-Command cargo -ErrorAction SilentlyContinue) {
            & npx @tauri-apps/cli build
            Write-Host "Tauri v2 Windows desktop release built under apps/desktop/src-tauri/target/release/bundle." -ForegroundColor Green
        } else {
            Write-Warning "Rust/Cargo not installed yet — frontend dist/ built cleanly; install rustup to bundle Tauri .msi/.exe."
        }
    } finally {
        Pop-Location
    }
}
