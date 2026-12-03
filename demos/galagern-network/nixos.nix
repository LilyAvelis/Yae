{ pkgs, ... }:

{
  imports = [ ./transport.nix ];

  # The WSL-generated shutdown guard calls /bin/true.
  wsl.extraBin = [ { src = "${pkgs.coreutils}/bin/true"; } ];
  wsl.wslConf.automount.enabled = false;
  wsl.wslConf.automount.mountFsTab = false;
  wsl.wslConf.interop.enabled = false;
  wsl.wslConf.interop.appendWindowsPath = false;
}
