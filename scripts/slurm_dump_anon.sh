#!/bin/bash
# Collect FastSim's inputs as slurm_dump.sh does, then anonymise them for
# sharing with anonymise_dump.py (see its docstring for what is replaced).
# The raw dump goes to a private temporary directory and is deleted when
# the script ends, whether it succeeds or not.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

usage () {
    cat <<'EOF'
Usage: slurm_dump_anon.sh [options]

Options:
  -s, --start DATETIME    Window start (as slurm_dump.sh). Default: 90 days ago.
  -e, --end DATETIME      Window end (as slurm_dump.sh). Default: now.
  -c, --slurm-conf PATH   slurm.conf to read (as slurm_dump.sh).
  -o, --outdir DIR        Anonymised output directory; must not exist.
                          Default: slurm_dump
      --impromptu PATTERN Mark reservations whose name matches PATTERN
                          (shell-style, e.g. "*repair*") as impromptu: they
                          are named resvNNNN_impromptu, so a shared config can
                          list "*_impromptu". Repeatable.
      --python PATH       Python with FastSim's requirements. Default: python3
      --no-tar            Don't write DIR.tar.gz.
  -h, --help              Show this help.
EOF
}

OUTDIR="slurm_dump"
PYTHON="python3"
TAR=1
DUMP_ARGS=()
ANON_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        -s|--start|-e|--end|-c|--slurm-conf) DUMP_ARGS+=("$1" "$2"); shift 2 ;;
        -o|--outdir)     OUTDIR="$2"; shift 2 ;;
        --impromptu)     ANON_ARGS+=(--impromptu "$2"); shift 2 ;;
        --python)        PYTHON="$2"; shift 2 ;;
        --no-tar)        TAR=0; shift ;;
        -h|--help)       usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -e "$OUTDIR" ]; then
    echo "$OUTDIR already exists" >&2
    exit 1
fi

RAW=$(umask 077 && mktemp -d "${TMPDIR:-/tmp}/fastsim_raw_dump.XXXXXX")
trap 'rm -rf "$RAW"' EXIT

# ${X[@]+"${X[@]}"}: an empty array under set -u in bash before 4.4
bash "$SCRIPT_DIR/slurm_dump.sh" ${DUMP_ARGS[@]+"${DUMP_ARGS[@]}"} --outdir "$RAW/slurm_dump" --no-tar
"$PYTHON" "$SCRIPT_DIR/anonymise_dump.py" "$RAW/slurm_dump" "$OUTDIR" ${ANON_ARGS[@]+"${ANON_ARGS[@]}"}

if [ "$TAR" -eq 1 ]; then
    tar -zcf "$OUTDIR.tar.gz" "$OUTDIR"
    echo "Wrote $OUTDIR/ and $OUTDIR.tar.gz"
fi
