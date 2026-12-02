{
  description = "cpp_psb development environment";
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
  };
  outputs = {
    self,
    nixpkgs,
  }: let
    system = "x86_64-linux";
    pkgs = import nixpkgs {
      inherit system;
      config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
    pkgsCpu = with pkgs; [
      gcc
      clang-tools
      clang
      cmake
      gnumake
    ];
    pkgsCuda = with pkgs.cudaPackages_12; [
      cudatoolkit
      cuda_cudart
      cuda_nvcc
    ];
    shellHook = ''
      export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
    '';
  in {
    devShells.${system} = {
      cpu = pkgs.mkShell {
        packages =
          pkgsCpu;
        inherit shellHook;
      };
      cuda = pkgs.mkShell {
        packages =
          pkgsCpu
          ++ pkgsCuda;
        inherit shellHook;
      };
      default =
        self.devShells.${system}.cpu;
    };
  };
}
