Set-Location $PSScriptRoot/..
Remove-Item pyxis/pyxis.pyd -ErrorAction SilentlyContinue
Remove-Item pyxis/pyxis_py*.so -ErrorAction SilentlyContinue
Remove-Item pyxis/pyxis_py*.pyd -ErrorAction SilentlyContinue
Remove-Item pyxis/_core*.so -ErrorAction SilentlyContinue
Remove-Item pyxis/_core*.pyd -ErrorAction SilentlyContinue
pixi run maturin develop
