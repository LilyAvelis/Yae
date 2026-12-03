{
  description = "Galagern transport for NixOS-WSL and an offline transport check";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/02c2b5b48355961ddce5bb2b7d5dd1a56449ed65";
    nixos-wsl.url = "github:nix-community/NixOS-WSL/add6b01c7ca72240046b5d541a74845423f1ee35";
    nixos-wsl.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs = { self, nixpkgs, nixos-wsl }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
    in
    {
      nixosModules.default = import ./nixos.nix;
      nixosConfigurations.galagern = nixpkgs.lib.nixosSystem {
        inherit system;
        modules = [
          nixos-wsl.nixosModules.default
          self.nixosModules.default
          {
            wsl.enable = true;
            system.stateVersion = "26.05";
            nix.settings.experimental-features = [ "nix-command" "flakes" ];
          }
        ];
      };
      packages.${system}.happ = import ./happ.nix { inherit pkgs; };
      checks.${system}.offline = pkgs.runCommand "galagern-transport-offline" {
        nativeBuildInputs = [ pkgs.curl pkgs.openssl pkgs.python3 ];
      } ''
        cp ${./fetch.py} fetch.py
        cp ${./bridge.py} bridge.py
        cp ${./offline_test.py} offline_test.py
        python3 -B offline_test.py
        touch "$out"
      '';
    };
}
