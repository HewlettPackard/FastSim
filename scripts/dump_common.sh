# Shared by the FastSim dump scripts (source it; don't run it).

# Print the slurm.conf the SLURM commands on this machine use, the way SLURM
# finds it: $SLURM_CONF if set, else the SLURM_CONF line of
# `scontrol show config` (the path the commands were built with or, in
# configless mode, the cached copy), else /etc/slurm/slurm.conf. Prints
# nothing if none of these is a readable file.
find_slurm_conf () {
    local candidate
    for candidate in \
        "${SLURM_CONF:-}" \
        "$(scontrol show config 2>/dev/null | awk '$1 == "SLURM_CONF" { print $3; exit }')" \
        /etc/slurm/slurm.conf
    do
        if [ -n "$candidate" ] && [ -r "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
}

# Today minus 90 days, at midnight (GNU date, then BSD date).
default_start () {
    date -d "90 days ago" +%Y-%m-%dT00:00:00 2>/dev/null || date -v-90d +%Y-%m-%dT00:00:00
}

# Write the time the dump starts to DIR/dump_time.txt, in local time like
# the dumps themselves (they carry no time zone). sacct and sacctmgr print
# "Unknown" for an end that was still open when they ran; FastSim's
# dump_time option reads this file to end such node events.
write_dump_time () {
    date +%Y-%m-%dT%H:%M:%S > "$1/dump_time.txt"
}
