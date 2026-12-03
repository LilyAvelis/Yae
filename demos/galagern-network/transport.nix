{ config, lib, pkgs, ... }:

let
  cfg = config.services.galagernTransport;
  policy = pkgs.writeText "galagern-origin.json" (builtins.toJSON {
    inherit (cfg) origins imageOrigins caFile;
  });
  code = pkgs.runCommand "galagern-transport-python" { } ''
    mkdir -p "$out"
    cp ${./fetch.py} "$out/fetch.py"
    cp ${./bridge.py} "$out/bridge.py"
  '';
  fetcher = pkgs.writeShellScriptBin "galagern-fetch" ''
    exec ${lib.getExe' pkgs.systemd "systemd-run"} --quiet --wait --pipe --collect \
      --unit=galagern-fetch --service-type=exec \
      --property=Requires=galagern-proxy-bridge.service \
      --property=After=galagern-proxy-bridge.service \
      --property=DynamicUser=yes --property=PrivateTmp=yes \
      --property=ProtectSystem=strict --property=ProtectHome=yes \
      --property=PrivateDevices=yes --property=NoNewPrivileges=yes \
      --property=CapabilityBoundingSet= --property=RestrictNamespaces=yes \
      --property='InaccessiblePaths=-/mnt -/run/WSL -/run/wsl' \
      --property=RestrictAddressFamilies=AF_INET \
      --property=NetworkNamespacePath=/run/netns/galagern-fetch \
      --property=TimeoutStartSec=40s --property=RuntimeMaxSec=40s \
      --property=TimeoutStopSec=1s --property=MemoryMax=128M --property=TasksMax=24 \
      --setenv=PATH=${pkgs.curl}/bin \
      --setenv=GALAGERN_FETCH_POLICY=${policy} \
      -- ${lib.getExe pkgs.python3} -B ${code}/fetch.py "$@"
  '';
  # systemd can accept IPAddressDeny even on a kernel that cannot enforce it.
  # Require both programs on this service before executing the provider.
  requireFirewall = pkgs.writeShellScript "galagern-require-firewall" ''
    set -eu
    cgroup=$(${lib.getExe' pkgs.systemd "systemctl"} show --property=ControlGroup --value galagern-egress.service)
    if [ -z "$cgroup" ] ||
      ! ${lib.getExe' pkgs.bpftools "bpftool"} -j cgroup show "/sys/fs/cgroup$cgroup" |
        ${lib.getExe pkgs.jq} -e 'map(.name) | (index("sd_fw_ingress") != null and index("sd_fw_egress") != null)' >/dev/null
    then
      printf '%s\n' 'Kernel firewall unavailable' |
        ${lib.getExe' pkgs.systemd "systemd-cat"} --identifier=galagern-egress --priority=err
      exit 1
    fi
  '';
  privateService = {
    DynamicUser = true;
    NoNewPrivileges = true;
    CapabilityBoundingSet = "";
    ProtectSystem = "strict";
    ProtectHome = true;
    PrivateDevices = true;
    RestrictNamespaces = true;
    InaccessiblePaths = [ "-/mnt" "-/run/WSL" "-/run/wsl" ];
    TimeoutStopSec = "1s";
  };
  hostAddress = addr:
    builtins.match "[0-9]{1,3}(\\.[0-9]{1,3}){3}" addr != null
    || builtins.match "[0-9a-fA-F]*:[0-9a-fA-F:]+" addr != null;
in
{
  options.services.galagernTransport = {
    origins = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ "https://example.com" "https://ru.wikipedia.org" ];
      description = "Exact HTTPS document origins on port 443.";
    };
    imageOrigins = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ "https://thumb.wikimedia.org" ];
      description = "Additional exact HTTPS image origins for passive article bundles.";
    };
    caFile = lib.mkOption {
      type = lib.types.str;
      default = "${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt";
      description = "Trusted CA bundle path for HTTPS validation.";
    };
    egress = {
      enable = lib.mkEnableOption "the private Galagern Xray egress service";
      package = lib.mkPackageOption pkgs "xray" { };
      credentialFile = lib.mkOption {
        type = lib.types.str;
        default = "/var/lib/galagern-network/private/xray.json";
        description = "Absolute runtime path to the owner-provided Xray credential.";
      };
      allowedAddresses = lib.mkOption {
        type = lib.types.listOf lib.types.str;
        default = [ ];
        description = "Literal IPv4 or IPv6 addresses of the provider endpoints.";
      };
    };
  };

  config = {
    assertions = lib.optionals cfg.egress.enable [
      {
        assertion = cfg.egress.allowedAddresses != [ ] && lib.all hostAddress cfg.egress.allowedAddresses;
        message = "Galagern egress requires one or more literal provider IP addresses.";
      }
      {
        assertion = lib.hasPrefix "/" cfg.egress.credentialFile
          && !(lib.hasPrefix "/nix/store/" cfg.egress.credentialFile)
          && !(lib.hasInfix ":" cfg.egress.credentialFile);
        message = "Galagern credential path must be absolute and outside the Nix store.";
      }
    ];

    environment.systemPackages = [ fetcher ];
    users.groups.galagern-transport = { };

    systemd.services.galagern-fetch-namespace = {
      description = "Loopback-only network namespace for the Galagern fetcher";
      wantedBy = [ "multi-user.target" ];
      before = [ "galagern-proxy-bridge.service" ];
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
      };
      path = [ pkgs.iproute2 ];
      script = ''
        if [ ! -e /run/netns/galagern-fetch ]; then
          ip netns add galagern-fetch
        fi
        ip -n galagern-fetch link set dev lo up
      '';
    };

    systemd.services.galagern-proxy-bridge = {
      description = "Private Galagern HTTPS CONNECT relay";
      wantedBy = [ "multi-user.target" ];
      requires = [ "galagern-fetch-namespace.service" ];
      after = [ "galagern-fetch-namespace.service" ];
      serviceConfig = privateService // {
        SupplementaryGroups = [ "galagern-transport" ];
        NetworkNamespacePath = "/run/netns/galagern-fetch";
        RestrictAddressFamilies = [ "AF_UNIX" "AF_INET" ];
        ExecStart = "${lib.getExe pkgs.python3} -B ${code}/bridge.py ${policy} /run/galagern-proxy/connect.sock";
        MemoryMax = "64M";
        TasksMax = 16;
        Restart = "on-failure";
      };
    };

    systemd.services.galagern-egress = lib.mkIf cfg.egress.enable {
      description = "Galagern provider egress";
      wantedBy = [ "multi-user.target" ];
      unitConfig.ConditionPathExists = cfg.egress.credentialFile;
      after = [ "network-online.target" ];
      wants = [ "network-online.target" ];
      serviceConfig = privateService // {
        Group = "galagern-transport";
        RuntimeDirectory = "galagern-proxy";
        RuntimeDirectoryMode = "0750";
        UMask = "0007";
        RestrictAddressFamilies = [ "AF_UNIX" "AF_INET" "AF_INET6" ];
        IPAddressDeny = "any";
        IPAddressAllow = cfg.egress.allowedAddresses;
        LoadCredential = "xray.json:${cfg.egress.credentialFile}";
        ExecStartPre = "+${requireFirewall}";
        ExecStart = "${lib.getExe' cfg.egress.package "xray"} run -c %d/xray.json";
        StandardOutput = "null";
        StandardError = "null";
        Restart = "on-failure";
        RestartSec = 10;
      };
    };
  };
}
