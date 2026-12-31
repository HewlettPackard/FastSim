"""
Loading a site-factor plug-in (#20).

This mirrors SLURM's PrioritySiteFactorPlugin. A site-defined term, the job's
site factor, is added to its multifactor priority without a weight: the
plug-in's own parameters (PrioritySiteFactorParameters) decide its scale.
SLURM calls the plug-in at submit (site_factor_g_set, from priority_p_set)
and once per PriorityCalcPeriod (site_factor_g_update, in the decay loop,
before every pending job's priority is recomputed).

A plug-in is a Python file that defines

    def create(parameters: dict, config) -> plugin

where `parameters` is the YAML's PrioritySiteFactorParameters mapping and
`config` is the run's (immutable) config. `create` checks the parameters,
raising ValueError on bad or unknown ones. The plug-in it returns has

    plugin.set(job, now) -> float
        The job's site factor, in priority points, at submit.
    plugin.update(now, pending_jobs, ended_jobs) -> None
        Once per PriorityCalcPeriod. May assign job.site_factor for any of
        the pending jobs. ended_jobs are the jobs that ended since the last
        call, in the order they ended.

Any outside data a plug-in needs is its own to read, from paths in its
parameters, as in SLURM, where slurmctld only stores the parameter string
(#60). A plug-in looks a job up by `job.trace_jid`: the trace job ID, which
a job split off when a node goes down keeps, as a requeued SLURM job keeps
its ID. Relative paths are best read from REPO_ROOT, as the plug-in path is.

Plug-ins live outside scheduler/ (the repo's plugins/ directory, or
anywhere else): no plug-in code belongs in core.
"""
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
"""A relative plug-in path is read from here, not from the working directory."""


def load_site_factor_plugin(config):
    """
    Load and create the plug-in that config's PrioritySiteFactorPlugin names.

    Returns None if no plug-in is configured.
    """
    path = getattr(config, "PrioritySiteFactorPlugin", None)
    parameters = getattr(config, "PrioritySiteFactorParameters", None)
    if not path:
        if parameters:
            raise ValueError("PrioritySiteFactorParameters is set but PrioritySiteFactorPlugin is not")
        return None
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError("PrioritySiteFactorParameters must be a mapping of parameter names to values")

    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"PrioritySiteFactorPlugin: no file at {path}")

    spec = importlib.util.spec_from_file_location(f"fastsim_site_factor_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    create = getattr(module, "create", None)
    if not callable(create):
        raise ValueError(f"PrioritySiteFactorPlugin {path} does not define create(parameters, config)")
    plugin = create(dict(parameters), config)
    for method in ("set", "update"):
        if not callable(getattr(plugin, method, None)):
            raise ValueError(f"PrioritySiteFactorPlugin {path}: the plug-in create() returned has no {method}()")
    return plugin
