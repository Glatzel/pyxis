if ($IsLinux -and $env:CI) {
    sudo apt update
    sudo apt install -y libudev-dev libc6-dev
}
