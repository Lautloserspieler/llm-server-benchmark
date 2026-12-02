"""Fuehrt die Installer-Skripte wirklich aus (PowerShell bzw. Bash).

Externe Programme (wsl, Windows-Features) werden durch PowerShell-Funktionen
ersetzt, sodass nichts installiert wird. Fehlt pwsh/bash, werden die Tests
uebersprungen; auf dem windows-latest-Runner der CI ist pwsh vorhanden.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PWSH = shutil.which("pwsh")
BASH = shutil.which("bash") if sys.platform != "win32" else None

needs_pwsh = pytest.mark.skipif(PWSH is None, reason="pwsh nicht installiert")
needs_bash = pytest.mark.skipif(BASH is None, reason="bash nicht verfuegbar")
# POSIX-Exitcodes sind 8 Bit breit: 3010 ("Neustart noetig") kommt dort als 194 an.
REBOOT_EXIT = 3010 if sys.platform == "win32" else 3010 % 256
# Attrappe fuer einen ausreichend neuen NVIDIA-Treiber.
DRIVER_OK = "function nvidia-smi { '590.44' }\n"


def _run(cmd: list[str], lang: str, extra_env: dict[str, str] | None = None):
    env = dict(os.environ)
    env.update({"LLMBENCH_LANG": lang, "NO_COLOR": "1"})
    env.update(extra_env or {})
    return subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )


@needs_pwsh
def test_all_powershell_files_parse(tmp_path):
    script = tmp_path / "parse.ps1"
    script.write_text(
        "$bad = 0\n"
        "foreach ($f in (Get-ChildItem scripts -Recurse -Include *.ps1,*.psm1,*.psd1)) {\n"
        "  $e = $null\n"
        "  [System.Management.Automation.Language.Parser]::ParseFile($f.FullName, [ref]$null, [ref]$e) | Out-Null\n"
        "  foreach ($x in $e) { Write-Output \"$($f.Name): $x\"; $bad++ }\n"
        "}\n"
        "exit $bad\n",
        encoding="utf-8",
    )
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "de")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _run_llama_zip_check(tmp_path: Path, entry_name: str):
    import zipfile

    archive = tmp_path / "package.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(entry_name, b"content")
    destination = tmp_path / "out"
    script = tmp_path / "check-zip.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$module = Import-Module ./scripts/lib/LlamaCpp.psm1 -Force -PassThru\n"
        "& $module { param($zip, $destination)\n"
        "  Assert-LlamaZipSafe -Zip $zip -Destination $destination\n"
        f"}} '{archive}' '{destination}'\n",
        encoding="utf-8",
    )
    return _run([PWSH, "-NoProfile", "-File", str(script)], "en"), destination


@needs_pwsh
def test_llama_zip_check_accepts_regular_entries(tmp_path: Path):
    proc, _ = _run_llama_zip_check(tmp_path, "bundle/llama-bench.exe")
    assert proc.returncode == 0, proc.stdout + proc.stderr


@needs_pwsh
def test_llama_zip_check_rejects_path_traversal(tmp_path: Path):
    proc, _ = _run_llama_zip_check(tmp_path, "../escape.txt")
    assert proc.returncode != 0
    assert not (tmp_path.parent / "escape.txt").exists()


@needs_pwsh
@pytest.mark.parametrize("forced", [False, True])
def test_windows_local_build_switches_compose_and_inspection_image(tmp_path, forced):
    script = tmp_path / "local-build.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$ast = [System.Management.Automation.Language.Parser]::ParseFile("
        f"'{ROOT.as_posix()}/scripts/DOCKER_BENCHMARK.ps1', [ref]$null, [ref]$null)\n"
        "$fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst]"
        " -and $n.Name -eq 'Ensure-BenchmarkImage' }, $true)\n"
        "Invoke-Expression $fn.Extent.Text\n"
        f"$BuildLocal = ${str(forced).lower()}\n"
        "$Root = 'test-root'; $Image = 'registry.invalid/pinned@sha256:synthetic'\n"
        "$env:LLMBENCH_DOCKER_BUILD_IMAGE = ''\n"
        "function T { param($key, $value) $key }\n"
        "function Write-UiStep {}\nfunction Write-UiWarn {}\n"
        "function docker { $global:LASTEXITCODE = 1 }\n"
        "function Invoke-Compose {\n"
        " if ($args[0] -ne '-f' -or $args[1] -notlike '*compose.build.yaml'"
        " -or $args[2] -ne 'build') { throw 'wrong build configuration' }\n"
        " if ($env:LLMBENCH_DOCKER_BUILD_IMAGE -ne 'llmbench-local:dev') { throw 'wrong build tag' }\n"
        " $script:built = $true\n}\n"
        "function Set-ContainerImageId {\n"
        " if (-not $script:built) { throw 'image absent' }\n"
        " if ($Image -ne 'llmbench-local:dev' -or $env:LLMBENCH_DOCKER_IMAGE -ne $Image)"
        " { throw 'inspection uses wrong image' }\n"
        " 'sha256:synthetic'\n}\n"
        "function Test-BenchmarkImageCompatible { $true }\n"
        "$id = Ensure-BenchmarkImage\n"
        "if ($id -ne 'sha256:synthetic') { throw 'wrong image id' }\n",
        encoding="utf-8",
    )
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "en")
    assert proc.returncode == 0, proc.stdout + proc.stderr


@needs_pwsh
@pytest.mark.parametrize(
    ("lang", "expected"),
    [("de", "erst nach einem Neustart aktiv"), ("en", "only becomes active after a restart")],
)
def test_docker_setup_reports_reboot_in_chosen_language(tmp_path, lang, expected):
    # WSL fehlt scheinbar und bleibt nach "Installation" unregistriert -> Neustart noetig.
    script = tmp_path / "reboot.ps1"
    script.write_text(
        f"$env:ProgramFiles = '{tmp_path.as_posix()}'\n"
        f"{DRIVER_OK}"
        "function wsl { }\n"
        "function Get-WindowsOptionalFeature { throw 'n/a' }\n"
        f"& '{(ROOT / 'scripts' / 'DOCKER_BENCHMARK.ps1').as_posix()}' -Action Setup\n"
        "exit $LASTEXITCODE\n",
        encoding="utf-8",
    )
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], lang, {"LLMBENCH_AUTO_INSTALL": "1"})
    assert proc.returncode == REBOOT_EXIT, proc.stdout + proc.stderr
    assert expected in proc.stdout


@needs_pwsh
def test_docker_setup_declined_install_fails_cleanly(tmp_path):
    script = tmp_path / "declined.ps1"
    script.write_text(
        f"$env:ProgramFiles = '{tmp_path.as_posix()}'\n"
        f"{DRIVER_OK}"
        "function wsl { }\n"
        "function Get-WindowsOptionalFeature { throw 'n/a' }\n"
        f"& '{(ROOT / 'scripts' / 'DOCKER_BENCHMARK.ps1').as_posix()}' -Action Setup\n"
        "exit $LASTEXITCODE\n",
        encoding="utf-8",
    )
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "en", {"LLMBENCH_AUTO_INSTALL": "0"})
    assert proc.returncode == 1
    assert "installation was declined" in proc.stdout
    # Kein PowerShell-Stacktrace mehr fuer den Nutzer.
    assert "CategoryInfo" not in proc.stdout + proc.stderr


@needs_pwsh
@pytest.mark.parametrize(
    ("stub", "expected"),
    [
        # Keine NVIDIA-Karte: gar nicht erst WSL/Docker installieren.
        (
            # Hide nvidia-smi discovery too: a real driver on the test host
            # otherwise bypasses Get-CimInstance and reaches WSL setup.
            "function Get-CimInstance { @() }\n"
            "function Get-Command { param($Name)\n"
            " if ($Name -eq 'nvidia-smi') { return $null }\n"
            " Microsoft.PowerShell.Core\\Get-Command @PSBoundParameters\n}\n",
            "No NVIDIA graphics card found",
        ),
        # Karte da, Treiber zu alt: Hinweis mit benoetigter Version.
        ("function nvidia-smi { '552.12' }\n", "552.12 is too old"),
    ],
)
def test_docker_setup_stops_early_without_suitable_nvidia_driver(tmp_path, stub, expected):
    script = tmp_path / "driver.ps1"
    script.write_text(
        f"$env:ProgramFiles = '{tmp_path.as_posix()}'\n"
        f"$env:SystemRoot = '{tmp_path.as_posix()}'\n"
        + stub
        + "function wsl { throw 'WSL darf nicht angefasst werden' }\n"
        f"& '{(ROOT / 'scripts' / 'DOCKER_BENCHMARK.ps1').as_posix()}' -Action Setup\n"
        "exit $LASTEXITCODE\n",
        encoding="utf-8",
    )
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "en", {"LLMBENCH_AUTO_INSTALL": "1"})
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert expected in proc.stdout
    assert "Checking WSL" not in proc.stdout  # WSL-/Docker-Schritte wurden nie erreicht


@needs_pwsh
def test_resume_command_keeps_forced_mode(tmp_path):
    # Ein erzwungener Docker-Modus darf nach dem Neustart nicht auf "auto" zurueckfallen.
    script = tmp_path / "resume.ps1"
    script.write_text(
        f"Import-Module '{(ROOT / 'scripts' / 'lib' / 'UI.psm1').as_posix()}' -Force -DisableNameChecking\n"
        "Initialize-LlmbenchUI\n"
        "Get-ResumeCommand 'START_BENCHMARK.bat'\n",
        encoding="utf-8",
    )
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "en", {"LLMBENCH_EXECUTION_MODE": "docker"})
    assert proc.returncode == 0, proc.stderr
    command = proc.stdout.strip()
    assert command.startswith('cmd.exe /c "set "LLMBENCH_EXECUTION_MODE=docker" && ')
    assert 'set "LLMBENCH_LANG=en"' in command
    assert command.endswith('START_BENCHMARK.bat""')


@needs_bash
@pytest.mark.parametrize(("lang", "expected"), [("de", "Wie lange soll der Test laufen?"), ("en", "How long should")])
def test_bash_ui_menu_uses_chosen_language(tmp_path, lang, expected):
    script = tmp_path / "menu.sh"
    script.write_text(
        "set -euo pipefail\n"
        f"source '{(ROOT / 'scripts' / 'lib' / 'ui.sh').as_posix()}'\n"
        "ui_benchmark_options\n"
        'echo "RESULT=$UI_DURATION/$UI_HARDWARE/$UI_STRESS"\n'
        "LLMBENCH_AUTO_INSTALL=0 ui_confirm_install Docker || echo DECLINED\n",
        encoding="utf-8",
    )
    proc = _run([BASH, str(script)], lang)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert expected in proc.stdout
    # Ohne Terminal gelten die Standardwerte, und ohne Zustimmung wird nichts installiert.
    assert "RESULT=medium/both/0" in proc.stdout
    assert "DECLINED" in proc.stdout
    assert not re.search(r"<[a-z]+\.[a-z_.]+>", proc.stdout), "unbekannter Text-Schluessel"


@needs_bash
def test_bash_language_choice_is_saved(tmp_path):
    fake_root = tmp_path / "repo"
    shutil.copytree(ROOT / "scripts", fake_root / "scripts")
    script = tmp_path / "lang.sh"
    script.write_text(
        f"source '{(fake_root / 'scripts' / 'lib' / 'ui.sh').as_posix()}'\nui_select_language\necho \"LANG=$LLMBENCH_LANG\"\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k != "LLMBENCH_LANG"}
    proc = subprocess.run(
        [BASH, str(script)], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    assert "LANG=de" in proc.stdout
    assert (fake_root / ".runtime" / "language").read_text().strip() == "de"


def test_bootstrap_keeps_chosen_language(tmp_path, monkeypatch):
    """Frueher schrieb jeder bootstrap-Lauf (z. B. bei START_BENCHMARK) stumpf 'de' zurueck."""
    from llmbench.bootstrap import bootstrap_config

    monkeypatch.setenv("LLMBENCH_LANG", "en")
    cfg_path = tmp_path / "benchmark.yaml"
    bootstrap_config(cfg_path, tmp_path)
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["project"]["language"] == "en"

    # Ohne gewaehlte Sprache bleibt ein vorhandener Eintrag erhalten.
    monkeypatch.delenv("LLMBENCH_LANG")
    bootstrap_config(cfg_path, tmp_path)
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["project"]["language"] == "en"



def test_auto_setup_only_prepares_docker_host_before_backend_choice():
    windows = (ROOT / "scripts" / "SETUP.ps1").read_text(encoding="utf-8-sig")
    linux = (ROOT / "setup.sh").read_text(encoding="utf-8")

    assert "$dockerAction = if ($mode -eq 'docker') { 'Setup' } else { 'Host' }" in windows
    assert "llmbench_prepare_docker_runtime" in linux

    win_backend = windows.index("'llmbench', 'select-backend'")
    win_models = windows.index("'llmbench', 'select-models'")
    assert win_backend < win_models

    linux_backend = linux.index("llmbench select-backend")
    linux_models = linux.index("llmbench select-models")
    assert linux_backend < linux_models


def test_auto_setup_does_not_run_legacy_container_project_setup():
    windows_docker = (ROOT / "scripts" / "DOCKER_BENCHMARK.ps1").read_text(encoding="utf-8-sig")
    linux_docker = (ROOT / "scripts" / "docker_common.sh").read_text(encoding="utf-8")

    win_runtime = windows_docker.split("function Setup-DockerBenchmark", 1)[1].split(
        "function Test-DockerBenchmarkReady", 1
    )[0]
    linux_runtime = linux_docker.split("llmbench_setup_docker()", 1)[1].split(
        "llmbench_docker_ready()", 1
    )[0]

    assert "container-setup" not in win_runtime
    assert "llmbench_docker_setup_project" not in linux_runtime


def test_setup_launchers_do_not_reenter_full_setup_wizard():
    windows = (ROOT / "scripts" / "SETUP.ps1").read_text(encoding="utf-8-sig")
    linux = (ROOT / "setup.sh").read_text(encoding="utf-8")

    assert "'START_BENCHMARK_CORE.ps1' @('-LlamaCppOnly')" in windows
    assert "'llmbench', 'setup'" not in windows
    assert "python -m llmbench setup" not in linux


def test_windows_successful_docker_setup_does_not_emit_fallback_path():
    windows = (ROOT / "scripts" / "SETUP.ps1").read_text(encoding="utf-8-sig")
    assert "} elseif ($rc -eq $RebootExitCode) {" in windows
    assert "} else {" in windows


def test_setup_launchers_offer_backend_install_and_selection():
    win = (ROOT / "scripts" / "SETUP.ps1").read_text(encoding="utf-8-sig")
    linux = (ROOT / "setup.sh").read_text(encoding="utf-8")

    assert ("'llmbench', 'select-backend'" in win) or ("llmbench select-backend" in win)
    assert "--choose-only" not in win
    assert "llmbench select-backend" in linux
    assert "--choose-only" not in linux


def test_backend_is_selected_before_backend_specific_models():
    win_setup = (ROOT / "scripts" / "SETUP.ps1").read_text(encoding="utf-8-sig")
    linux_setup = (ROOT / "setup.sh").read_text(encoding="utf-8")
    win_start = (ROOT / "scripts" / "START_BENCHMARK.ps1").read_text(encoding="utf-8-sig")
    linux_start = (ROOT / "START_BENCHMARK.sh").read_text(encoding="utf-8")

    assert "'llmbench', 'select-backend'" in win_setup
    assert "'llmbench', 'select-models'" in win_setup
    assert win_setup.index("'llmbench', 'select-backend'") < win_setup.index("'llmbench', 'select-models'")

    assert "llmbench select-backend" in linux_setup
    assert "llmbench select-models" in linux_setup
    assert linux_setup.index("llmbench select-backend") < linux_setup.index("llmbench select-models")

    assert "-m llmbench select-backend" in win_start
    assert "-m llmbench select-models" in win_start
    assert win_start.index("-m llmbench select-backend") < win_start.index("-m llmbench select-models")

    assert "llmbench select-backend" in linux_start
    assert "llmbench select-models" in linux_start
    assert linux_start.index("llmbench select-backend") < linux_start.index("llmbench select-models")


def test_setup_and_start_prepare_selected_models_immediately():
    windows_setup = (ROOT / "scripts" / "SETUP.ps1").read_text(encoding="utf-8-sig")
    linux_setup = (ROOT / "setup.sh").read_text(encoding="utf-8")
    windows_start = (ROOT / "scripts" / "START_BENCHMARK.ps1").read_text(encoding="utf-8-sig")
    windows_core = (ROOT / "scripts" / "START_BENCHMARK_CORE.ps1").read_text(encoding="utf-8-sig")
    linux_start = (ROOT / "START_BENCHMARK.sh").read_text(encoding="utf-8")

    for content in (windows_setup, linux_setup, windows_start, windows_core, linux_start):
        assert "select-models" in content
        assert "--prepare" in content


def test_benchmark_launchers_offer_installed_backend_selection():
    win = (ROOT / "scripts" / "START_BENCHMARK.ps1").read_text(encoding="utf-8-sig")
    linux = (ROOT / "START_BENCHMARK.sh").read_text(encoding="utf-8")

    assert ("-m llmbench select-backend" in win) or ("'llmbench', 'select-backend'" in win)
    assert "--choose-only" in win
    assert "llmbench select-backend" in linux
    assert "--choose-only" in linux


def test_auto_mode_keeps_backend_orchestration_on_host():
    win = (ROOT / "scripts" / "START_BENCHMARK.ps1").read_text(encoding="utf-8-sig")
    linux = (ROOT / "START_BENCHMARK.sh").read_text(encoding="utf-8")

    assert 'if ($Mode -eq "docker") {' in win
    assert 'if [ "$(uname -s)" = "Linux" ] && [ "$EXECUTION_MODE" = "docker" ]; then' in linux


# --------------------------------------------------------------------------- llama.cpp (Windows)

_LLAMA_MODULES = (
    f"Import-Module '{(ROOT / 'scripts' / 'lib' / 'UI.psm1').as_posix()}' -Force -DisableNameChecking\n"
    f"Import-Module '{(ROOT / 'scripts' / 'lib' / 'LlamaCpp.psm1').as_posix()}' -Force -DisableNameChecking\n"
    "Initialize-LlmbenchUI\n"
    "function Asset($n) { [pscustomobject]@{ name = $n; browser_download_url = \"https://example.invalid/$n\" } }\n"
)


def _release(*versions: str, vulkan: bool = True) -> str:
    assets = []
    for version in versions:
        assets += [f"(Asset 'llama-b1-bin-win-cuda-{version}-x64.zip')", f"(Asset 'cudart-llama-bin-win-cuda-{version}-x64.zip')"]
    if vulkan:
        assets.append("(Asset 'llama-b1-bin-win-vulkan-x64.zip')")
    assets.append("(Asset 'llama-b1-bin-win-cpu-x64.zip')")
    return "$release = [pscustomobject]@{ tag_name = 'b1'; assets = @(" + ", ".join(assets) + ") }\n"


@needs_pwsh
@pytest.mark.parametrize(
    ("versions", "nvidia", "preference", "expected"),
    [
        # Screenshot-Fall: Treiber meldet CUDA 13.0, es gibt nur 13.4 -> danach 12.4, Vulkan, CPU.
        (("13.4", "12.4"), "@{ SupportedCudaMajor = 13; Cuda = [version]'13.0'; ComputeCap = [version]'8.6' }", "auto",
         "cuda-13.4,cuda-12.4,vulkan,cpu"),
        # Passende Version <= Treiber zuerst, neuere derselben Familie danach.
        (("13.4", "13.0", "12.4"), "@{ SupportedCudaMajor = 13; Cuda = [version]'13.0'; ComputeCap = [version]'8.6' }",
         "auto", "cuda-13.0,cuda-13.4,cuda-12.4,vulkan,cpu"),
        # Pascal (6.1): CUDA 13 unterstuetzt die Karte nicht mehr.
        (("13.4", "12.4"), "@{ SupportedCudaMajor = 13; Cuda = [version]'13.0'; ComputeCap = [version]'6.1' }", "auto",
         "cuda-12.4,vulkan,cpu"),
        # Treiber kann nur CUDA 12: keine CUDA-13-Builds.
        (("13.4", "12.4"), "@{ SupportedCudaMajor = 12; Cuda = [version]'12.8'; ComputeCap = [version]'8.6' }", "auto",
         "cuda-12.4,vulkan,cpu"),
        (("13.4", "12.4"), "$null", "auto", "cpu"),
        (("13.4", "12.4"), "@{ SupportedCudaMajor = 13; Cuda = [version]'13.0' }", "vulkan", "vulkan"),
    ],
)
def test_llama_candidate_order(tmp_path, versions, nvidia, preference, expected):
    script = tmp_path / "order.ps1"
    script.write_text(
        _LLAMA_MODULES
        + _release(*versions)
        + f"$nvidia = {nvidia}\n"
        + f"(Get-LlamaPackageCandidates -Release $release -Nvidia $nvidia -Preference '{preference}' | "
        "ForEach-Object { $_.Backend }) -join ','\n",
        encoding="utf-8",
    )
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "en")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == expected


def _install_script(tmp_path: Path, probe_results: str) -> Path:
    # Echte Zip-Dateien mit Platzhalter-Programmen; Download = Kopie, Probe = vorgegebene Ergebnisse.
    script = tmp_path / "install.ps1"
    script.write_text(
        _LLAMA_MODULES
        + _release("13.4", "12.4")
        + f"$work = '{tmp_path.as_posix()}'\n"
        "$pkg = Join-Path $work 'pkg'; New-Item -ItemType Directory -Force $pkg | Out-Null\n"
        "Set-Content (Join-Path $pkg 'llama-bench.exe') 'x'; Set-Content (Join-Path $pkg 'llama-server.exe') 'x'\n"
        "$zip = Join-Path $work 'pkg.zip'; Compress-Archive -Path (Join-Path $pkg '*') -DestinationPath $zip -Force\n"
        "$nvidia = @{ SupportedCudaMajor = 13; Cuda = [version]'13.0'; ComputeCap = [version]'8.6' }\n"
        "$candidates = @(Get-LlamaPackageCandidates -Release $release -Nvidia $nvidia)\n"
        f"$script:results = @({probe_results})\n"
        "$script:calls = 0\n"
        "$prober = { param($exe) $r = $script:results[$script:calls]; $script:calls++;"
        " [pscustomobject]@{ Success = ($r -eq 0); ExitCode = $r; Output = ''; DeviceLine = $null } }\n"
        "$downloader = { param($url, $out, $label) Copy-Item $zip $out }\n"
        "$llamaDir = Join-Path $work 'tools/llama.cpp'\n"
        "try {\n"
        "  $result = Install-LlamaFromCandidates -Candidates $candidates -LlamaDir $llamaDir"
        " -ProbeLog (Join-Path $work 'probe.log') -Downloader $downloader -Prober $prober\n"
        "  \"CHOSEN=$($result.Candidate.Backend)\"\n"
        "  \"INSTALLED=$(Test-Path (Join-Path $llamaDir 'llama-bench.exe'))\"\n"
        "} catch { \"FAILED=$($_.Exception.Message)\"; exit 1 }\n",
        encoding="utf-8",
    )
    return script


@needs_pwsh
def test_llama_install_falls_back_after_crash(tmp_path):
    # Wie auf dem Screenshot: cuda-13.4 stuerzt mit 0xC0000005 ab -> cuda-12.4 wird installiert.
    script = _install_script(tmp_path, "-1073741819, 0")
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "en")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "CHOSEN=cuda-12.4" in proc.stdout
    assert "INSTALLED=True" in proc.stdout
    assert "cuda-13.4 does not start on this machine (0xC0000005 – crash (access violation))" in proc.stdout
    assert "0xC0000005" in (tmp_path / "probe.log").read_text(encoding="utf-8-sig")
    assert not list((tmp_path / "tools").glob(".llama-staging-*")), "Staging-Ordner wurden nicht aufgeraeumt"


@needs_pwsh
def test_llama_install_reports_all_attempts_when_nothing_starts(tmp_path):
    script = _install_script(tmp_path, "-1073741819, -1073741819, -1073741795, 1")
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "en")
    assert proc.returncode == 1
    assert "No llama.cpp build starts on this machine" in proc.stdout
    for line in ("- cuda-13.4: 0xC0000005", "- cuda-12.4: 0xC0000005", "- vulkan: 0xC000001D", "- cpu: exit code 1"):
        assert line in proc.stdout


def test_powershell_files_with_non_ascii_have_bom():
    # Windows PowerShell 5.1 liest UTF-8 ohne BOM als ANSI - Umlaute/Striche in
    # Texten wuerden dann verstuemmelt ("â€“" statt "–").
    bad = []
    for path in sorted((ROOT / "scripts").rglob("*.ps*1")):
        data = path.read_bytes()
        if any(byte > 0x7F for byte in data) and not data.startswith(b"\xef\xbb\xbf"):
            bad.append(str(path.relative_to(ROOT)))
    assert not bad, "Nicht-ASCII ohne UTF-8-BOM: " + ", ".join(bad)


@needs_pwsh
@pytest.mark.skipif(sys.platform == "win32", reason="nutzt Shell-Skripte als Attrappe fuer .exe")
@pytest.mark.parametrize(("server_exit", "expected_success"), [(0, "True"), (3, "False")])
def test_llama_probe_also_starts_llama_server(tmp_path, server_exit, expected_success):
    # llama-bench laeuft, llama-server stuerzt ab -> Build gilt als nicht lauffaehig (Fallback greift).
    for name, body in (
        ("llama-bench.exe", "echo 'Device 0: Fake GPU'; exit 0"),
        ("llama-server.exe", f"echo 'server says hi'; exit {server_exit}"),
    ):
        exe = tmp_path / name
        exe.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        exe.chmod(0o755)
    script = tmp_path / "probe.ps1"
    script.write_text(
        _LLAMA_MODULES
        + f"$p = Invoke-LlamaBenchProbe '{(tmp_path / 'llama-bench.exe').as_posix()}'\n"
        "\"SUCCESS=$($p.Success)\"; \"EXIT=$($p.ExitCode)\"; $p.Output\n",
        encoding="utf-8",
    )
    proc = _run([PWSH, "-NoProfile", "-File", str(script)], "en")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"SUCCESS={expected_success}" in proc.stdout
    assert "server says hi" in proc.stdout
    if server_exit:
        assert f"EXIT={server_exit}" in proc.stdout
        assert "llama-server:" in proc.stdout


def test_windows_host_setup_accepts_cpu_only_docker():
    """Host orchestration must check working Docker before requiring NVIDIA."""
    source = (ROOT / "scripts" / "DOCKER_BENCHMARK.ps1").read_text(encoding="utf-8-sig")
    body = source.split("function Setup-DockerHost {", 1)[1].split("function Setup-DockerBenchmark", 1)[0]
    assert body.index("Test-DockerDesktopReady") < body.index("Assert-NvidiaDriver")
    assert "if ($Action -eq 'Host'" in body
    assert "(T 'docker.ready')" in body


def test_saved_selection_is_not_reasked_by_default():
    source = (ROOT / "scripts" / "START_BENCHMARK.ps1").read_text(encoding="utf-8-sig")
    assert "LLMBENCH_RECONFIGURE" in source
    assert "selectionState -ne 'ready'" in source


def test_setup_selects_backend_before_models():
    source = (ROOT / "scripts" / "SETUP.ps1").read_text(encoding="utf-8-sig")
    assert source.index("'select-backend'") < source.index("'select-models'")
