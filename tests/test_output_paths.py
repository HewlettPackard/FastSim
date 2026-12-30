"""Where post-processing and plotting write their output (issue #13)."""
from pathlib import Path

import pandas as pd

import plotting
import post_process
from aux_funcs import job_history_to_df
from controller import Controller
from logging_setup import setup_run_logs
from sim_inputs import job, write_inputs

SIM_START, SIM_END = "2024-01-02T00:00:00", "2024-01-03T00:00:00"
REPO = Path(__file__).resolve().parent.parent
OUTPUTS = {"jobs_df_processed.pkl", "true_jobs_df.pkl", "sim_jobs_df.pkl", "sim_segments_df.pkl",
           "compare_df.pkl", "summary.csv"}


def results_pickle(tmp_path):
    """Simulate two tiny jobs; return the path of the results pickle."""
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    config = write_inputs(inputs, [job("1", 1), job("2", 2)])
    output = inputs / "results.pkl"
    controller = Controller(config, str(output), run_logs=setup_run_logs(output))
    controller.run_sim()
    job_history_to_df(controller.job_history).to_pickle(output)
    return output


def only_subdir(root):
    (sub,) = [p for p in Path(root).iterdir()]
    return sub


def test_default_roots_are_the_repos_ignored_directories():
    # Before, the defaults were ../processed_results and ../figures, taken
    # from the current directory: the repo's parent when run from the repo.
    assert post_process.DEFAULT_OUT_ROOT == REPO / "processed_results"
    assert plotting.DEFAULT_FIG_ROOT == REPO / "figures"
    ignored = (REPO / ".gitignore").read_text().splitlines()
    assert "/processed_results/" in ignored and "/figures/" in ignored


def test_post_process_default_does_not_depend_on_the_current_directory(tmp_path, monkeypatch):
    results = results_pickle(tmp_path)
    # Stand-in for the repo's processed_results/, so the test writes nothing there.
    monkeypatch.setattr(post_process, "DEFAULT_OUT_ROOT", tmp_path / "repo" / "processed_results")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    out_dir = post_process.run(pd.Timestamp(SIM_START), pd.Timestamp(SIM_END), results)
    assert out_dir == only_subdir(tmp_path / "repo" / "processed_results")
    assert out_dir.name.startswith("results_")
    assert {p.name for p in out_dir.iterdir()} == OUTPUTS
    assert not any(work.iterdir())
    assert not (tmp_path / "processed_results").exists()


def test_post_process_out_root(tmp_path):
    results = results_pickle(tmp_path)
    out_root = tmp_path / "mine"
    out_dir = post_process.run(pd.Timestamp(SIM_START), pd.Timestamp(SIM_END), results, out_root=out_root)
    assert out_dir == only_subdir(out_root)
    assert {p.name for p in out_dir.iterdir()} == OUTPUTS


def test_post_process_cli_out_root(tmp_path, monkeypatch):
    results = results_pickle(tmp_path)
    monkeypatch.setattr(post_process, "DEFAULT_OUT_ROOT", tmp_path / "repo" / "processed_results")
    monkeypatch.chdir(tmp_path)
    argv = ["--sim-start", SIM_START, "--sim-end", SIM_END, "--results-fp", str(results)]
    # An explicit relative --out-root is taken from the current directory,
    # as usual for command-line paths.
    assert post_process.main(argv + ["--out-root", "elsewhere"]) == 0
    assert {p.name for p in only_subdir(tmp_path / "elsewhere").iterdir()} == OUTPUTS
    assert not (tmp_path / "repo").exists()


def stub_plotting(monkeypatch):
    """Skip loading and drawing; record the figure directory main() uses."""
    used = {}
    monkeypatch.setattr(plotting, "load_pickled_results", lambda results_dir: (None,) * 4)
    monkeypatch.setattr(plotting, "run_all_plots", lambda *args: used.setdefault("fig_dir", args[-1]))
    return used


def test_plotting_default_does_not_depend_on_the_current_directory(tmp_path, monkeypatch):
    used = stub_plotting(monkeypatch)
    monkeypatch.setattr(plotting, "DEFAULT_FIG_ROOT", tmp_path / "repo" / "figures")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    plotting.main(["--results-dir", "processed_results/run_20240101_000000",
                   "--sim-start", SIM_START, "--sim-end", SIM_END])
    assert used["fig_dir"] == tmp_path / "repo" / "figures" / "run_20240101_000000"
    assert used["fig_dir"].is_dir()
    assert not any(work.iterdir())


def test_plotting_honors_fig_root(tmp_path, monkeypatch):
    # --fig-root used to be parsed and then ignored.
    used = stub_plotting(monkeypatch)
    plotting.main(["--results-dir", "processed_results/run.v2_20240101_000000",
                   "--sim-start", SIM_START, "--sim-end", SIM_END,
                   "--fig-root", str(tmp_path / "figs")])
    # The whole directory name is kept, dots included.
    assert used["fig_dir"] == tmp_path / "figs" / "run.v2_20240101_000000"
    assert used["fig_dir"].is_dir()


def test_make_fig_dir_defaults_to_the_default_root(tmp_path, monkeypatch):
    monkeypatch.setattr(plotting, "DEFAULT_FIG_ROOT", tmp_path / "repo" / "figures")
    monkeypatch.chdir(tmp_path)
    fig_dir = plotting.make_fig_dir()
    assert fig_dir.parent == tmp_path / "repo" / "figures"
    assert fig_dir.is_dir()
