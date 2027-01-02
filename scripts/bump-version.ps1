Set-Location $PSScriptRoot/..
$version = "0.0.46"

# rust
$cargoTomlPath = "./rust/Cargo.toml"
(Get-Content -Path $cargoTomlPath) -replace '^version = .*', "version = `"$version`"" | Set-Content -Path $cargoTomlPath
Write-Host "Updated rust version to $version"
Set-Location rust
cargo update
Set-Location $PSScriptRoot/..

# python
$cargoTomlPath = "./python/Cargo.toml"
(Get-Content -Path $cargoTomlPath) -replace '^version = .*', "version = `"$version`"" | Set-Content -Path $cargoTomlPath
Write-Host "Updated python version to $version"
Set-Location python
cargo update
pixi update
Set-Location $PSScriptRoot/..

# pyxis-gnss
$cargoTomlPath = "./tools/pyxis-gnss/Cargo.toml"
(Get-Content -Path $cargoTomlPath) -replace '^version = .*', "version = `"$version`"" | Set-Content -Path $cargoTomlPath
Write-Host "Updated pyxis-gnss version to $version"
Set-Location tools/pyxis-gnss
cargo update
Set-Location $PSScriptRoot/..

# pyxis-cli
$cargoTomlPath = "./tools/pyxis-cli/Cargo.toml"
(Get-Content -Path $cargoTomlPath) -replace '^version = .*', "version = `"$version`"" | Set-Content -Path $cargoTomlPath
Write-Host "Updated pyxis-cli version to $version"
Set-Location tools/pyxis-cli
cargo update
Set-Location $PSScriptRoot/..

# fuzz-pyxis-nmea
Set-Location fuzz/fuzz-pyxis-nmea
cargo update
Set-Location $PSScriptRoot/..
