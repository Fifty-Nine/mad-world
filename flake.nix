{
  description = "mad-world: a small computer strategy game";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    uv2nix = {
      url = "github:adisbladis/uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
    };

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      uv2nix,
      pyproject-nix,
      pyproject-build-systems,
      ...
    }:
    let
      inherit (nixpkgs) lib;
      forAllSystems = lib.genAttrs lib.systems.flakeExposed;

      project = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          python = pkgs.python312;

          workspace = uv2nix.lib.workspace.loadWorkspace {
            workspaceRoot = ./.;
          };

          # Base Python set from pyproject.nix builders.
          basePySet = pkgs.callPackage pyproject-nix.build.packages {
            inherit python;
          };

          # Overlay resolving build-system requirements (hatchling) plus
          # every locked dependency as wheels.
          overlays = lib.composeManyExtensions [
            pyproject-build-systems.overlays.default
            (workspace.mkPyprojectOverlay {
              sourcePreference = "wheel";
            })
          ];

          pythonSet = basePySet.overrideScope (
            lib.composeManyExtensions [
              overlays
              # hatchling editable builds require the `editables` module.
              (final: prev: {
                mad-world = prev.mad-world.overrideAttrs (old: {
                  nativeBuildInputs = old.nativeBuildInputs or [ ] ++ [
                    final.editables
                  ];
                });
              })
            ]
          );

          # Editable overlay so the workspace package resolves live source.
          editablePythonSet = pythonSet.overrideScope (
            workspace.mkEditablePyprojectOverlay {
              root = "$REPO_ROOT";
            }
          );

          devEnv = editablePythonSet.mkVirtualEnv "mad-world-dev-env" workspace.deps.all;
        in
        {
          packages.default = pythonSet.mkVirtualEnv "mad-world-env" workspace.deps.all;

          devShells.default = pkgs.mkShell {
            packages = [
              devEnv
              pkgs.uv
              pkgs.gh
            ];
            env = {
              # Stop uv from managing its own interpreter; use the nix one.
              UV_PYTHON = python.interpreter;
              UV_PYTHON_DOWNLOADS = "never";
              # Resolved by mkEditablePyprojectOverlay at runtime.
              UV_NO_SYNC = "1";
              UV_UNLOCK = "1";
              UV_PROJECT_ENVIRONMENT = "${devEnv}";
              VIRTUAL_ENV = "${devEnv}";
            };
            shellHook = ''
              unset PYTHONPATH
              export REPO_ROOT=$(git rev-parse --show-toplevel)
            '';
          };
        }
      );
    in
    {
      packages = lib.mapAttrs (_: p: p.packages) project;
      devShells = lib.mapAttrs (_: p: p.devShells) project;
    };
}
