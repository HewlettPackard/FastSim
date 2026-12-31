"""
Tests for the dump scripts (scripts/*.sh) and the anonymiser
(scripts/anonymise_dump.py), #22.

The shell scripts run against fake sacct, sacctmgr, sinfo, sreport, scontrol
and sshare commands put first on PATH: each logs its arguments and prints a
small made-up site's data in the format the real command prints it.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aux_funcs import SUBMIT_LINE_OPTIONS, get_sbatch_cli_arg, job_history_to_df
from config import read_slurm_conf_params
from controller import Controller
from data_reader import SlurmDataReader
from logging_setup import setup_run_logs

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import anonymise_dump  # noqa: E402

# A made-up site. Every name that must not survive anonymisation is listed
# in SECRETS.
SLURM_CONF = """\
# Made-up site
ClusterName=bigcluster
SlurmctldHost=ctl-host01(10.0.0.1)
AccountingStoragePass=hunter2
PriorityWeightAge=1000
PriorityWeightFairshare=2000
PriorityDecayHalfLife=14-0
SchedulerParameters=bf_window=2880,bf_continue
Prolog=/home/opsadmin/prolog.sh
NodeName=DEFAULT Weight=1 NodeAddr=10.0.1.1 Features=cpu
NodeName=n[1-3] CPUs=8 RealMemory=1000
NodeName=n4 Weight=5 Features=cpu,bigmem NodeHostname=bignode.site.example
NodeSet=big Feature=bigmem
PartitionName=p Nodes=ALL MaxTime=2-00:00:00 PriorityTier=1 AllowAccounts=physics,chem Default=YES
PartitionName=q Nodes=big PriorityJobFactor=2 AllowGroups=climate-team QOS=normal
"""

ASSOCS = """\
User|Account|ParentName|Partition|Share|MaxJobs|MaxSubmit|Flags|
|root||||||None|
root|root|||1|||None|
|physics|root||40|||None|
|chem|root||60|||None|
alice|physics|||1|||None|
bob|chem|||3|||None|
carol|chem|||1|||None|
dave|chem|||1|||None|
zed|chem|||1|||Deleted|
"""

JOB_HEADER = (
    "User|Account|AllocNodes|ConsumedEnergyRaw|ExitCode|Flags|JobID|JobName|Partition|QOS|"
    "Reason|ReqNodes|Start|State|End|Elapsed|Submit|SubmitLine|Timelimit|"
)


def _job(user, account, jid, name, submit_line, submit, start, end, nodes=2, partition="p"):
    return (
        f"{user}|{account}|{nodes}|0|0:0|SchedMain|{jid}|{name}|{partition}|normal|None|{nodes}|"
        f"2024-01-02T{start}|COMPLETED|2024-01-02T{end}|01:00:00|2024-01-02T{submit}|"
        f"{submit_line}|02:00:00|"
    )


JOB_ROWS = [
    _job("alice", "physics", 101, "alice_sim", "sbatch --account=physics -o /home/alice/out.log /home/alice/run.sh",
         "00:05:00", "00:10:00", "01:10:00"),
    # a newline in the job name and in the submit line (sacct prints them as is)
    _job("bob", "chem", 102, "bob\nstep2", "sbatch --dependency=afterok:101 --wrap='cd /home/bob\n./go'",
         "00:06:00", "01:10:00", "02:10:00"),
    _job("carol", "chem", 103, "carol_proj", "salloc --reservation=climate-proj -N 1 --account chem",
         "00:07:00", "00:20:00", "01:20:00", nodes=1),
    _job("alice", "physics", 104, "alice_sim", "sbatch -w n[1-2] -b 2024-01-02T03:00:00 -J alice_sim job.sh",
         "00:08:00", "03:00:00", "04:00:00"),
    _job("dave", "chem", 105, "x", "/home/dave/bin/sbatch -x n4 --mail-user=dave@site.example a.sh",
         "00:09:00", "02:10:00", "03:10:00"),
    _job("bob", "chem", 106, "big", "sbatch -p q -N 1 b.sh", "00:10:00", "00:15:00", "01:15:00",
         nodes=1, partition="q"),
]
SPLIT_JOB = 1  # JOB_ROWS[1], job 102, spans three lines
JOBS = "\n".join([JOB_HEADER, *JOB_ROWS]) + "\n"

EVENTS = """\
Cluster|NodeName|TimeStart|TimeEnd|State|Reason|User|
bigcluster||2024-01-01T00:00:00|Unknown|||slurm|
bigcluster|n3|2024-01-02T05:00:00|2024-01-02T06:00:00|DOWN|alice broke it|opsadmin|
bigcluster|n2|2024-01-02T07:00:00|Unknown|DRAIN|ticket 4711 for bob|opsadmin|
"""

QOS = """\
Name|Priority|GrpTRES|GrpJobs|GrpSubmit|MaxTRESPU|MaxJobsPU|MaxJobsPA|MaxSubmitPU|MaxSubmitPA|MaxSubmit|MaxJobs|
normal|0|||||||||||
"""

# sinfo prints aligned columns; the script turns runs of spaces into "|".
SINFO = """\
RESV_NAME      STATE  START_TIME           END_TIME             DURATION  NODELIST
climate-proj   ACTIVE 2024-01-02T00:00:00  2024-01-02T06:00:00  06:00:00  n4
"""

# sreport -p -n: no header
SREPORT = "node-repair|n3|2024-01-02T08:00:00|2024-01-02T09:00:00|\n"

SSHARE = """\
Account|User|RawShares|
root||1|
 physics||40|
  physics|alice|1|
 chem||60|
  chem|bob|3|
"""

SECRETS = [
    "alice", "bob", "carol", "dave", "zed", "physics", "chem", "climate", "node-repair",
    "bigcluster", "ctl-host01", "10.0.", "hunter2", "opsadmin", "/home", "site.example",
    "broke", "4711", "step2", "--account", "--mail-user", "bignode",
]

FAKE_COMMANDS = {
    "sacct": 'cat "$FAKE_DATA/jobs"',
    "sacctmgr": (
        'case "$*" in\n'
        '  *association*) cat "$FAKE_DATA/assocs" ;;\n'
        '  *events*) cat "$FAKE_DATA/events" ;;\n'
        '  *qos*) cat "$FAKE_DATA/qos" ;;\n'
        "esac"
    ),
    "sinfo": 'cat "$FAKE_DATA/sinfo"',
    "sreport": 'cat "$FAKE_DATA/sreport"',
    "sshare": 'cat "$FAKE_DATA/sshare"',
    "scontrol": (
        'if [ -n "${FAKE_SCONTROL_CONF:-}" ]; then\n'
        '  echo "SLURM_CONF              = $FAKE_SCONTROL_CONF"\n'
        '  echo "SLURM_VERSION           = 24.05.3"\n'
        "fi"
    ),
}


def write_fake_commands(bin_dir):
    """Write the fake SLURM commands; they read their data from $FAKE_DATA."""
    for name, body in FAKE_COMMANDS.items():
        command = bin_dir / name
        command.write_text(f'#!/bin/bash\necho "{name} $*" >> "$FAKE_LOG"\n{body}\n')
        command.chmod(0o755)


@pytest.fixture(scope="session")
def fake_bin(tmp_path_factory):
    # Written once: on macOS the first run of a new executable is slow.
    bin_dir = tmp_path_factory.mktemp("fake_bin")
    write_fake_commands(bin_dir)
    return bin_dir


def make_site(tmp_path, bin_dir):
    """A made-up site's data for the fake commands in bin_dir; returns a
    function that runs a script with them first on PATH."""
    data = tmp_path / "fake_data"
    data.mkdir()
    for name, text in {
        "jobs": JOBS, "assocs": ASSOCS, "events": EVENTS, "qos": QOS,
        "sinfo": SINFO, "sreport": SREPORT, "sshare": SSHARE,
    }.items():
        (data / name).write_text(text)
    (tmp_path / "site_slurm.conf").write_text(SLURM_CONF)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path / "tmp"),
        "FAKE_DATA": str(data),
        "FAKE_LOG": str(tmp_path / "commands.log"),
        "FAKE_SCONTROL_CONF": str(tmp_path / "site_slurm.conf"),
    }
    (tmp_path / "tmp").mkdir()

    def run(script, *args, check=True, **extra_env):
        result = subprocess.run(
            ["bash", str(SCRIPTS / script), *args], cwd=tmp_path, env={**env, **extra_env},
            capture_output=True, text=True,
        )
        if check:
            assert result.returncode == 0, result.stderr
        return result

    run.tmp_path = tmp_path
    run.log = lambda: (tmp_path / "commands.log").read_text().splitlines()
    return run


@pytest.fixture
def site(tmp_path, fake_bin):
    return make_site(tmp_path, fake_bin)


@pytest.fixture(scope="module")
def raw_dump_once(tmp_path_factory, fake_bin):
    """One raw dump from the fake site, made once for the module."""
    tmp_path = tmp_path_factory.mktemp("site")
    make_site(tmp_path, fake_bin)("slurm_dump.sh", "--no-tar")
    dump = tmp_path / "slurm_dump"
    (dump / "dump_time.txt").write_text("2024-01-02T12:00:00\n")
    return dump


@pytest.fixture
def raw_dump(raw_dump_once, tmp_path):
    """A copy of the raw dump the test may change."""
    return Path(shutil.copytree(raw_dump_once, tmp_path / "slurm_dump"))


def make_controller(dump, tmp_path, impromptu, extra_yaml=""):
    """A simulator set up on every file of a dump."""
    names = {
        "job_dump": "sacct_jobs.csv", "slurm_conf": "slurm.conf", "assocs_dump": "sacctmgr_assocs.csv",
        "qos_dump": "sacctmgr_qos.csv", "node_events_dump": "sacctmgr_events.csv",
        "resv_dump_current": "sinfo_resv.csv", "resv_dump_historic": "sreport_resv.csv",
        "dump_time": "dump_time.txt",
    }
    yaml = "".join(f'{key}: "{dump / name}"\n' for key, name in names.items())
    yaml += (
        'considered_partitions: ["p", "q"]\n'
        "sim_start: '2024-01-02T00:00:00'\n"
        "sim_end: '2024-01-03T00:00:00'\n"
        f"impromptu_reservation_names: {impromptu!r}\n"
        "PriorityWeightAge: 1000\nPriorityWeightFairshare: 2000\n" + extra_yaml
    )
    config = tmp_path / f"{dump.name}.yaml"
    config.write_text(yaml)
    output = tmp_path / f"{dump.name}.pkl"
    return Controller(str(config), str(output), run_logs=setup_run_logs(output))


def run_dump(dump, tmp_path, impromptu, extra_yaml=""):
    """Run the simulator on every file of a dump; return the results."""
    controller = make_controller(dump, tmp_path, impromptu, extra_yaml)
    controller.run_sim()
    return job_history_to_df(controller.job_history).set_index("jid").sort_index()


def read_lines(path):
    return path.read_text(encoding="ISO-8859-1").splitlines()


# ---- slurm_dump.sh -------------------------------------------------------

def test_slurm_dump_writes_every_file(site):
    site("slurm_dump.sh", "-s", "2024-01-01", "-e", "2024-01-03", "--no-tar")
    dump = site.tmp_path / "slurm_dump"
    assert sorted(os.listdir(dump)) == [
        "dump_time.txt", "sacct_jobs.csv", "sacctmgr_assocs.csv", "sacctmgr_events.csv",
        "sacctmgr_qos.csv", "sinfo_resv.csv", "slurm.conf", "sreport_resv.csv",
    ]
    # SC1: the historic reservations get a header the reader can use
    assert read_lines(dump / "sreport_resv.csv") == [
        "Name|Nodes|Start|End|", "node-repair|n3|2024-01-02T08:00:00|2024-01-02T09:00:00|",
    ]
    assert read_lines(dump / "sinfo_resv.csv")[0] == "RESV_NAME|STATE|START_TIME|END_TIME|DURATION|NODELIST|"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", (dump / "dump_time.txt").read_text().strip())
    assert (dump / "slurm.conf").read_text() == SLURM_CONF
    assert not (site.tmp_path / "slurm_dump.tar.gz").exists()


def test_slurm_dump_passes_the_window_and_asks_for_deleted_flags(site):
    site("slurm_dump.sh", "--start", "2024-01-01T06:00:00", "--end", "2024-01-03", "--no-tar")
    log = site.log()
    (sacct,) = [line for line in log if line.startswith("sacct ")]
    assert "--starttime=2024-01-01T06:00:00 --endtime=2024-01-03" in sacct
    (sreport,) = [line for line in log if line.startswith("sreport ")]
    assert "start=2024-01-01T06:00:00 end=2024-01-03" in sreport
    (events,) = [line for line in log if "events" in line]
    assert "Start=2024-01-01T06:00:00 End=2024-01-03" in events
    # DR3: deleted associations are kept, marked by Flags
    (assocs,) = [line for line in log if "association" in line]
    assert "withDeleted" in assocs and assocs.endswith(",Flags")
    (qos,) = [line for line in log if " qos " in line]
    assert qos.count("GrpSubmit") == 1


def test_slurm_dump_tars_by_default_and_refuses_an_existing_outdir(site):
    site("slurm_dump.sh", "-o", "dump1")
    assert (site.tmp_path / "dump1.tar.gz").exists()
    result = site("slurm_dump.sh", "-o", "dump1", check=False)
    assert result.returncode != 0


@pytest.mark.parametrize("how", ["option", "SLURM_CONF", "scontrol"])
def test_slurm_dump_finds_slurm_conf_as_slurm_does(site, how):
    chosen = site.tmp_path / "chosen.conf"
    chosen.write_text("NodeName=chosen\n")
    args, env = ["--no-tar"], {}
    if how == "option":
        args += ["-c", str(chosen)]
    elif how == "SLURM_CONF":
        env["SLURM_CONF"] = str(chosen)
    else:
        env["FAKE_SCONTROL_CONF"] = str(chosen)
    site("slurm_dump.sh", *args, **env)
    assert (site.tmp_path / "slurm_dump" / "slurm.conf").read_text() == "NodeName=chosen\n"


def test_slurm_dump_without_a_slurm_conf_is_an_error(site):
    if Path("/etc/slurm/slurm.conf").exists():
        pytest.skip("this machine has /etc/slurm/slurm.conf")
    result = site("slurm_dump.sh", check=False, FAKE_SCONTROL_CONF="")
    assert result.returncode != 0
    assert "--slurm-conf" in result.stderr
    assert not (site.tmp_path / "slurm_dump").exists()


def test_the_dump_runs_in_the_simulator(raw_dump, tmp_path):
    # The whole raw dump loads; open events end at the dump time.
    dump = raw_dump
    reader = SlurmDataReader(type("C", (), {
        "slurm_conf": str(dump / "slurm.conf"), "node_events_dump": str(dump / "sacctmgr_events.csv"),
        "resv_dump_current": None, "resv_dump_historic": str(dump / "sreport_resv.csv"),
        "job_dump": None, "qos_dump": None, "dump_time": str(dump / "dump_time.txt"),
        "impromptu_reservation_names": ["*repair*"],
    }))
    events = reader.get_node_events(None, "2024-01-02T00:00:00")
    assert list(events.TimeEnd.astype(str)) == ["2024-01-02 06:00:00", "2024-01-02 12:00:00"]
    df_resv, _, _ = reader.get_reservations("2024-01-02T00:00:00", "2024-01-03T00:00:00")
    assert list(df_resv.RESV_NAME) == ["node-repair"]
    results = run_dump(dump, tmp_path, ["*repair*"])
    # Job 102's record is split over lines and the reader drops it
    # (DR13); job 105 excludes n4 and runs.
    assert sorted(results.index) == ["101", "103", "104", "105", "106"]


def test_sacctmgr_share_header_gives_real_shares(raw_dump, tmp_path):
    # SC3: sacctmgr prints the Shares field under the header "Share"; the
    # loader used to miss it and give every association 1.
    controller = make_controller(raw_dump, tmp_path, ["*repair*"])
    accounts = {node.name: node.shares for node in controller.fairtree.levels[1]}
    assert accounts == {"physics": 40, "chem": 60}


# ---- anonymise_dump.py ---------------------------------------------------

def test_no_name_survives(raw_dump, tmp_path):
    anonymise_dump.anonymise(raw_dump, tmp_path / "anon", ["*repair*"])
    for path in (tmp_path / "anon").iterdir():
        text = path.read_text(encoding="ISO-8859-1").lower()
        for secret in SECRETS:
            assert secret.lower() not in text, f"{secret!r} in {path.name}"


def test_names_map_the_same_everywhere_and_keep_their_order(raw_dump, tmp_path):
    counts = anonymise_dump.anonymise(raw_dump, tmp_path / "anon", ["*repair*"])
    anon = tmp_path / "anon"
    assert counts["users"] == 8  # alice bob carol dave zed root, and the events' slurm and opsadmin
    assocs = read_lines(anon / "sacctmgr_assocs.csv")
    assert assocs[0] == "User|Account|ParentName|Partition|Share|MaxJobs|MaxSubmit|Flags|"
    # Shares and the Deleted flag are kept; root stays root
    assert "|root||||||None|" in assocs
    assert any(line.endswith("|1|||Deleted|") for line in assocs)
    assert [line.split("|")[4] for line in assocs[3:5]] == ["40", "60"]
    # accounts sort as before: chem < physics, so acct0001 is chem
    assert assocs[3].split("|")[1] == "acct0002" and assocs[4].split("|")[1] == "acct0001"
    jobs = [line.split("|") for line in read_lines(anon / "sacct_jobs.csv")[1:]]
    users = {fields[6]: fields[0] for fields in jobs}
    assert users["101"] == users["104"] != users["102"]
    assert users["102"] == users["106"]
    # the same job name maps to the same stand-in (singleton dependencies)
    names = {fields[6]: fields[7] for fields in jobs}
    assert names["101"] == names["104"] and names["101"].startswith("job")


def test_submit_lines_keep_only_the_options_fastsim_reads(raw_dump, tmp_path):
    anonymise_dump.anonymise(raw_dump, tmp_path / "anon", ["*repair*"])
    jobs = {fields[6]: fields[17] for fields in
            (line.split("|") for line in read_lines(tmp_path / "anon" / "sacct_jobs.csv")[1:])}
    resv = read_lines(tmp_path / "anon" / "sinfo_resv.csv")[1].split("|")[0]
    assert jobs == {
        "101": "sbatch",
        "102": "sbatch --dependency=afterok:101",
        "103": f"salloc --reservation={resv}",
        "104": "sbatch --begin=2024-01-02T03:00:00 --nodelist=n[1-2]",
        "105": "sbatch --exclude=n4",
        "106": "sbatch",
    }


@pytest.mark.parametrize("line", [
    "sbatch --dependency=afterok:1:2 -w n[1-3] job.sh --reservation=fake",
    "srun -u -N2 --reservation r1,r2 -x n1 a.out",
    "salloc --begin -1 -d singleton",
    "/usr/bin/sbatch -dafter:5 -bnow+1hour script",
    "sbatch -- --nodelist=n1",
    "",
])
def test_rebuilt_submit_lines_parse_the_same(line):
    maps = anonymise_dump.Maps([])
    for name in anonymise_dump._submit_line_reservations(line):
        maps.reservation.add(name)
    maps.freeze()
    rebuilt = anonymise_dump.rebuild_submit_line(line, maps)
    for column, (long, short) in SUBMIT_LINE_OPTIONS.items():
        original = get_sbatch_cli_arg(line, long=long, short=short)
        if column == "ReservationArg" and original:
            original = ",".join(maps.reservation[name] for name in original.split(","))
        assert get_sbatch_cli_arg(rebuilt, long=long, short=short) == original


def test_impromptu_reservations_are_marked(raw_dump, tmp_path):
    counts = anonymise_dump.anonymise(raw_dump, tmp_path / "anon", ["*repair*"])
    assert counts["impromptu reservations"] == 1
    (sreport,) = read_lines(tmp_path / "anon" / "sreport_resv.csv")[1:]
    assert re.fullmatch(r"resv\d{4}_impromptu", sreport.split("|")[0])
    (sinfo,) = read_lines(tmp_path / "anon" / "sinfo_resv.csv")[1:]
    assert re.fullmatch(r"resv\d{4}", sinfo.split("|")[0])


def test_slurm_conf_keeps_only_what_fastsim_reads(raw_dump, tmp_path):
    anonymise_dump.anonymise(raw_dump, tmp_path / "anon", [])
    clean = tmp_path / "anon" / "slurm.conf"
    assert clean.read_text() == (
        "PriorityWeightAge=1000\n"
        "PriorityWeightFairshare=2000\n"
        "PriorityDecayHalfLife=14-0\n"
        "SchedulerParameters=bf_window=2880,bf_continue\n"
        "NodeName=DEFAULT Weight=1 Features=cpu\n"
        "NodeName=n[1-3] CPUs=8\n"
        "NodeName=n4 Weight=5 Features=cpu,bigmem\n"
        "NodeSet=big Feature=bigmem\n"
        "PartitionName=p Nodes=ALL MaxTime=2-00:00:00 PriorityTier=1\n"
        "PartitionName=q Nodes=big PriorityJobFactor=2 QOS=normal\n"
    )
    # The reader gets the same nodes, partitions and parameters from both.
    def read(conf):
        reader = SlurmDataReader(type("C", (), {
            "slurm_conf": str(conf), "node_events_dump": None, "resv_dump_current": None,
            "resv_dump_historic": None, "job_dump": None, "qos_dump": None, "dump_time": None,
            "impromptu_reservation_names": [],
        }))
        return (
            (reader.get_node_and_partition_data_from_slurm_conf(["p", "q"]), reader.get_node_cpus()),
            read_slurm_conf_params(conf),
        )
    (raw_parts, raw_params), (clean_parts, clean_params) = read(raw_dump / "slurm.conf"), read(clean)
    assert raw_params == clean_params
    assert repr(raw_parts) == repr(clean_parts)


def test_the_anonymised_dump_schedules_the_same(raw_dump, tmp_path):
    # Every job starts and ends at the same time on the same nodes, from
    # the raw and from the anonymised dump. The split record (job 102) is
    # left out here: the reader drops it from the raw dump (DR13).
    rows = [row for i, row in enumerate(JOB_ROWS) if i != SPLIT_JOB]
    (raw_dump / "sacct_jobs.csv").write_text("\n".join([JOB_HEADER, *rows]) + "\n")
    raw = run_dump(raw_dump, tmp_path, ["*repair*"])
    anonymise_dump.anonymise(raw_dump, tmp_path / "anon", ["*repair*"])
    anon = run_dump(tmp_path / "anon", tmp_path, ["*_impromptu"])
    columns = ["start", "end", "nodes", "submit", "partition", "qos", "reservation"]
    assert list(anon.index) == list(raw.index) == ["101", "103", "104", "105", "106"]
    assert anon[columns[:-1]].astype(str).equals(raw[columns[:-1]].astype(str))
    # job 103 ran in its reservation from both dumps, under the stand-in name
    assert raw.reservation["103"] == "climate-proj"
    assert re.fullmatch(r"resv\d{4}", anon.reservation["103"])
    assert raw.user.nunique() == anon.user.nunique()


def test_a_job_split_over_lines_runs_from_the_anonymised_dump(raw_dump, tmp_path):
    # DR13: the reader drops job 102 from the raw dump; the anonymiser joins
    # its lines back into one record, so the job runs.
    anonymise_dump.anonymise(raw_dump, tmp_path / "anon", ["*repair*"])
    anon = run_dump(tmp_path / "anon", tmp_path, ["*_impromptu"])
    assert "102" in anon.index


def test_a_split_record_is_joined_and_a_broken_one_dropped(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    (raw / "sacct_jobs.csv").write_text(
        "User|JobID|JobName|SubmitLine|\n"
        "u1|1|first\nsecond|sbatch\n-w n1|\n"   # one record over three lines
        "u2|2|has|a|pipe|sbatch|\n"             # too many fields: can't be read
        "u3|3|ok|sbatch|\n"
    )
    counts = anonymise_dump.anonymise(raw, out)
    assert counts["dropped records"] == {"sacct_jobs.csv": 1}
    assert read_lines(out / "sacct_jobs.csv") == [
        "User|JobID|JobName|SubmitLine|",
        "user0001|1|job0001|sbatch --nodelist=n1|",
        "user0002|3|job0002|sbatch|",
    ]


def test_the_user_id_that_cancelled_a_job_is_replaced(tmp_path):
    # sacct's State is "CANCELLED by <uid>" for a job someone cancelled
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    (raw / "sacct_jobs.csv").write_text(
        "JobID|State|\n1|CANCELLED by 54321|\n2|CANCELLED by 12345|\n3|CANCELLED by 54321|\n4|COMPLETED|\n"
    )
    counts = anonymise_dump.anonymise(raw, out)
    assert counts["cancelling user IDs"] == 2
    assert read_lines(out / "sacct_jobs.csv")[1:] == [
        "1|CANCELLED by 0002|", "2|CANCELLED by 0001|", "3|CANCELLED by 0002|", "4|COMPLETED|",
    ]


def test_unknown_files_are_left_out_and_unknown_columns_refused(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "notes.txt").write_text("alice\n")
    (raw / "sub").mkdir()
    (raw / "sacctmgr_qos.csv").write_text(QOS)
    counts = anonymise_dump.anonymise(raw, tmp_path / "out1")
    assert counts["files left out"] == ["notes.txt", "sub"]
    assert os.listdir(tmp_path / "out1") == ["sacctmgr_qos.csv"]
    (raw / "sacct_jobs.csv").write_text("User|WorkDir|\nalice|/home/alice|\n")
    with pytest.raises(SystemExit, match="WorkDir"):
        anonymise_dump.anonymise(raw, tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


def test_a_supplementary_reservations_file_keeps_only_what_the_reader_reads(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sinfo_resv.csv").write_text("RESV_NAME|STATE|START_TIME|END_TIME|DURATION|NODELIST|\n"
                                        "climate-proj|ACTIVE|a|b|c|n1|\n")
    (raw / "extra.csv").write_text("job_id|array_pos|submit_time|user|account|partition|reservation|\n"
                                   "7|3|t|alice|physics|p|climate-proj|\n")
    anonymise_dump.anonymise(raw, tmp_path / "out", supplementary_resv="extra.csv")
    assert read_lines(tmp_path / "out" / "extra.csv") == ["job_id|array_pos|reservation", "7|3|resv0001"]


# ---- slurm_dump_anon.sh, slurm_dump_user.sh, check_dump_access.sh --------

def test_slurm_dump_anon_leaves_no_raw_dump(site):
    site("slurm_dump_anon.sh", "--impromptu", "*repair*", "--python", sys.executable,
         "-s", "2024-01-01", "-e", "2024-01-03")
    anon = site.tmp_path / "slurm_dump"
    assert (site.tmp_path / "slurm_dump.tar.gz").exists()
    assert os.listdir(site.tmp_path / "tmp") == []
    assert "resv0002_impromptu" in (anon / "sreport_resv.csv").read_text()
    for path in anon.iterdir():
        text = path.read_text(encoding="ISO-8859-1").lower()
        assert not [secret for secret in SECRETS if secret.lower() in text], path.name
    assert any("--starttime=2024-01-01" in line for line in site.log())


def test_slurm_dump_anon_deletes_the_raw_dump_when_it_fails(site):
    result = site("slurm_dump_anon.sh", "--python", "false", check=False)
    assert result.returncode != 0
    assert os.listdir(site.tmp_path / "tmp") == []
    assert not (site.tmp_path / "slurm_dump").exists()


def test_slurm_dump_user_finds_slurm_conf_and_records_the_dump_time(site):
    site("slurm_dump_user.sh")
    dump = site.tmp_path / "slurm_dump"
    assert (dump / "slurm.conf").read_text() == SLURM_CONF
    assert (dump / "dump_time.txt").exists()
    assert read_lines(dump / "sacctmgr_assocs.csv")[:2] == ["Account|User|ParentName|Partition|Shares", "root||||1"]


def test_check_dump_access_reports_the_slurm_conf_scontrol_gives(site):
    result = site("check_dump_access.sh")
    (line,) = [line for line in result.stdout.splitlines() if line.startswith("slurm.conf")]
    assert line.split()[-1] == str(site.tmp_path / "site_slurm.conf")
