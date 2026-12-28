{
  description = "chatter-llm: custom Twitch chatter LLM from scratch";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
      };

      commonPackages = [
        pkgs.ruff
        pkgs.rsync
      ];

      pythonCpu = pkgs.python313.withPackages (
        ps: with ps; [
          torch
          numpy
          pytest
          tokenizers
          datasets
          huggingface-hub
          tensorboard
        ]
      );

      pythonRocm = pkgs.python313.withPackages (
        ps: with ps; [
          torchWithRocm
          numpy
          pytest
          tokenizers
          datasets
          huggingface-hub
          tensorboard
        ]
      );
      rocmShell = pkgs.mkShell {
        name = "chatter-llm-rocm";
        packages = [
          pythonRocm
          pkgs.rocmPackages.rocminfo
          pkgs.rocmPackages.rocm-smi
        ]
        ++ commonPackages;

        shellHook = ''
          export PYTORCH_ALLOC_CONF="expandable_segments:True"
          export PYTORCH_HIP_ALLOC_CONF="expandable_segments:True"
        '';
      };
    in
    {
      devShells.${system} = {
        # Default ROCm shell (local RX 9070 XT and homelab dual R9700, all gfx1201)
        default = rocmShell;
        rocm = rocmShell;

        # Lightweight CPU fallback (e.g. laptops without ROCm)
        cpu = pkgs.mkShell {
          name = "chatter-llm-cpu";
          packages = [ pythonCpu ] ++ commonPackages;
        };
      };
    };
}
