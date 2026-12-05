{
  description = "xsaved development and integration tests";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/dd3cfcafd3168dacca0c76edcb40f60247041ade";

  outputs = { self, nixpkgs }:
    let
      eachLinux = nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ];
      environment = system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          postgres = pkgs.postgresql_17.withPackages (p: [ p.pgvector p.pgroonga ]);
          python = pkgs.python3.withPackages (p: [ p.psycopg p.pytest ]);
        in { inherit pkgs postgres python; };
    in {
      devShells = eachLinux (system:
        let
          inherit (environment system) pkgs postgres python;
          cli = pkgs.writeShellScriptBin "xsaved" ''
            export PYTHONPATH="$XSAVED_CHECKOUT/src"
            exec ${python}/bin/python -m xsaved "$@"
          '';
        in {
          default = pkgs.mkShell {
            packages = [ cli python postgres pkgs.git pkgs.uv pkgs.gallery-dl ];
            XSAVED_TEST_PG_BIN = "${postgres}/bin";
            shellHook = ''
              export XSAVED_CHECKOUT="$(git rev-parse --show-toplevel)" || exit 1
              export XSAVED_DEV_ROOT="$(mktemp -d /tmp/xsaved-dev.XXXXXXXX)" || exit 1
              export XSAVED_CONFIG=/dev/null
              export XSAVED_DATA_DIR="$XSAVED_DEV_ROOT/data"
              export XSAVED_DATABASE_URL="host=$XSAVED_DEV_ROOT user=postgres dbname=postgres"
              export XSAVED_GPU_LOCK="$XSAVED_DEV_ROOT/gpu.lock"
              export XSAVED_GALLERY_DL="${pkgs.gallery-dl}/bin/gallery-dl"
              export UV_PROJECT_ENVIRONMENT="$XSAVED_CHECKOUT/.venv"
              for pg_var in ''${!PG@}; do unset "$pg_var"; done
              unset VIRTUAL_ENV PYTHONPATH XSAVED_X_USER XSAVED_COOKIES_FROM_BROWSER
              unset XSAVED_PUBLISH XSAVED_UNPUBLISH
              mkdir -p "$XSAVED_DATA_DIR"
              touch "$XSAVED_GPU_LOCK"
            '';
          };
        });
      checks = eachLinux (system:
        let inherit (environment system) pkgs postgres python;
        in {
          pytest = pkgs.runCommand "xsaved-pytest" {
            nativeBuildInputs = [ python postgres ];
            XSAVED_TEST_PG_BIN = "${postgres}/bin";
          } ''
            cp -r ${self} source
            chmod -R u+w source
            cd source
            python -m pytest -q
            touch "$out"
          '';
        });
    };
}
