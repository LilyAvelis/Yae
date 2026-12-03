{ pkgs ? import <nixpkgs> {} }:

pkgs.stdenvNoCC.mkDerivation rec {
  pname = "happ-galagern";
  version = "4.8.11";
  src = pkgs.fetchurl {
    url = "https://github.com/Happ-proxy/happ-desktop/releases/download/${version}/Happ.linux.x64.deb";
    hash = "sha256-dmZHsothpN3EWXC0eTHntWSM9zoXu4zb/5OVeifH/xU=";
  };

  nativeBuildInputs = [ pkgs.dpkg pkgs.autoPatchelfHook pkgs.makeWrapper ];
  buildInputs = with pkgs; [
    stdenv.cc.cc.lib libGL libX11 libSM libICE libXext libXi libXtst
    e2fsprogs fontconfig freetype libgpg-error qt6.qtwayland openssl
  ];
  dontWrapQtApps = true;
  dontUnpack = true;

  installPhase = ''
    runHook preInstall
    dpkg -x "$src" .
    mkdir -p "$out/libexec" "$out/bin"
    cp -a opt/happ "$out/libexec/happ"
    addAutoPatchelfSearchPath "$out/libexec/happ/lib"
    makeWrapper "$out/libexec/happ/bin/Happ" "$out/bin/happ" \
      --prefix PATH : "${pkgs.lib.makeBinPath [ pkgs.coreutils pkgs.iproute2 pkgs.lsb-release pkgs.net-tools pkgs.procps ]}" \
      --set SSL_CERT_FILE "${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt" \
      --set QT_PLUGIN_PATH "$out/libexec/happ/lib/plugins" \
      --set QML_IMPORT_PATH "$out/libexec/happ/lib/qml"
    runHook postInstall
  '';
}