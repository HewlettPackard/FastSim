#!/bin/bash
# Collect FastSim's inputs on a SLURM login node. Needs access to every
# user's accounting data (sacct -a, sacctmgr, sreport); with normal-user
# privileges use slurm_dump_user.sh instead. The dump holds real user,
# account and reservation names: to share it, use slurm_dump_anon.sh.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
. "$SCRIPT_DIR/dump_common.sh"

usage () {
    cat <<'EOF'
Usage: slurm_dump.sh [options]

Options:
  -s, --start DATETIME   Window start for the job trace, node events and
                         historic reservations. Format YYYY-MM-DD[THH:MM:SS].
                         Default: 90 days ago.
  -e, --end DATETIME     Window end. Default: now.
  -o, --outdir DIR       Output directory; must not exist. Default: slurm_dump
  -c, --slurm-conf PATH  slurm.conf to copy. Default: $SLURM_CONF if set, else
                         the SLURM_CONF that `scontrol show config` reports,
                         else /etc/slurm/slurm.conf
      --no-tar           Don't write DIR.tar.gz.
  -h, --help             Show this help.

Writes sacct_jobs.csv, sacctmgr_assocs.csv, sacctmgr_qos.csv,
sacctmgr_events.csv, sinfo_resv.csv, sreport_resv.csv, slurm.conf and
dump_time.txt (see the README's "Input Data" for the config keys).
EOF
}

STARTTIME=$(default_start)
ENDTIME=$(date +%Y-%m-%dT%H:%M:%S)
OUTDIR="slurm_dump"
SLURM_CONF_PATH=""
TAR=1

while [ $# -gt 0 ]; do
    case "$1" in
        -s|--start)      STARTTIME="$2"; shift 2 ;;
        -e|--end)        ENDTIME="$2"; shift 2 ;;
        -o|--outdir)     OUTDIR="$2"; shift 2 ;;
        -c|--slurm-conf) SLURM_CONF_PATH="$2"; shift 2 ;;
        --no-tar)        TAR=0; shift ;;
        -h|--help)       usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[ -n "$SLURM_CONF_PATH" ] || SLURM_CONF_PATH=$(find_slurm_conf)
if [ -z "$SLURM_CONF_PATH" ] || [ ! -r "$SLURM_CONF_PATH" ]; then
    echo "No readable slurm.conf found; give one with --slurm-conf" >&2
    exit 1
fi

mkdir "$OUTDIR"
write_dump_time "$OUTDIR"
echo "FastSim dump: $STARTTIME -> $ENDTIME into $OUTDIR"

# withDeleted keeps associations deleted since the window, which the
# window's jobs may still belong to; Flags marks them "Deleted".
sacctmgr -p show association withDeleted \
    format=User,Account,ParentName,Partition,Shares,MaxJobs,MaxSubmit,Flags \
    > "$OUTDIR/sacctmgr_assocs.csv"

sacct -ap --allocations --noconvert --starttime="$STARTTIME" --endtime="$ENDTIME" \
    --format=User,Account,AllocNodes,ConsumedEnergyRaw,ExitCode,Flags,JobID,JobName,Partition,QOS,Reason,ReqNodes,Start,State,End,Elapsed,Submit,SubmitLine,Timelimit \
    > "$OUTDIR/sacct_jobs.csv"

sinfo --reservation | sed -E "s/ +/|/g" | sed "s/$/|/" > "$OUTDIR/sinfo_resv.csv"

# sreport has no header-only option: -n drops its title lines and the
# header together, so the header is written here.
{
    echo "Name|Nodes|Start|End|"
    sreport reservation Utilization -p -n start="$STARTTIME" end="$ENDTIME" format=Name,Nodes,Start,End
} > "$OUTDIR/sreport_resv.csv"

sacctmgr -p show events Start="$STARTTIME" End="$ENDTIME" > "$OUTDIR/sacctmgr_events.csv"

sacctmgr -p list qos \
    format=Name,Priority,GrpTRES,GrpJobs,GrpSubmit,MaxTRESPerUser,MaxJobsPU,MaxJobsPA,MaxSubmitPU,MaxSubmitPA,MaxSubmit,MaxJobs \
    > "$OUTDIR/sacctmgr_qos.csv"

cp "$SLURM_CONF_PATH" "$OUTDIR/slurm.conf"

if [ "$TAR" -eq 1 ]; then
    tar -zcf "$OUTDIR.tar.gz" "$OUTDIR"
    echo "Wrote $OUTDIR/ and $OUTDIR.tar.gz"
else
    echo "Wrote $OUTDIR/"
fi
