param([int[]]$Seeds = @(42), [int[]]$Res = @(392, 512))
# Sıralı koşular; DONE.json yoksa (ör. WinError 1455) günlük saklanır ve bir kez yeniden denenir.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
foreach ($s in $Seeds) {
  foreach ($r in $Res) {
    $done = "outputs\course_res512\runs\r${r}_s${s}\DONE.json"
    for ($try = 1; $try -le 2 -and -not (Test-Path $done); $try++) {
      $log = "outputs\course_res512\train_r${r}_s${s}.txt"
      if (Test-Path $log) { Move-Item $log "outputs\course_res512\train_r${r}_s${s}_failed_try$($try-1).txt" -Force }
      & $py scripts\course_res512.py train --res $r --seed $s *> $log
      if (Test-Path $done) { "BITTI r$r s$s" } else { "HATA r$r s$s deneme $try" }
    }
  }
}
"TUMU_BITTI"
