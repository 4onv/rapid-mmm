"""The business F Colab notebook's own code, run cell by cell with stand-ins:
the GPU check on a machine without nvidia-smi, the environment each fit gets,
and the sampler settings on their way from the settings cell to Meridian."""

import importlib.util
import json
import pathlib
import subprocess
import types

import pytest

from rapid_mmm import meridian_export as mx
from rapid_mmm.diagnose import DataNotReady
from rapid_mmm.errors import UserValueError

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "meridian_business_f"


def cell(having: str) -> str:
    """The source of the one code cell that contains ``having``."""
    nb = json.loads((EXAMPLE / "meridian_business_f.ipynb").read_text(encoding="utf-8"))
    found = [s for s in ("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code") if having in s]
    assert len(found) == 1, having
    return found[0]


def settings(**changes) -> dict:
    ns: dict = {}
    exec(cell("RUN_LEAKY_2_3 = False"), ns)
    assert set(changes) <= set(ns)
    return {**ns, **changes}


def machine_check(monkeypatch, nvidia_smi, use_gpu=False):
    monkeypatch.setattr(subprocess, "run", nvidia_smi)
    cpu = types.SimpleNamespace(Path=lambda p: types.SimpleNamespace(read_text=lambda: "flags : avx2"))
    exec(cell("nvidia-smi"), {"pathlib": cpu, "subprocess": subprocess, "USE_GPU": use_gpu,
                              "sys": types.SimpleNamespace(version_info=(3, 12))})


def missing(*a, **k):
    raise FileNotFoundError(2, "No such file or directory", "nvidia-smi")


def test_a_runtime_without_nvidia_smi_has_no_gpu(monkeypatch, capsys):
    machine_check(monkeypatch, missing)
    assert capsys.readouterr().out.splitlines()[-1] == "No GPU"


@pytest.mark.parametrize("nvidia_smi", [
    missing, lambda *a, **k: types.SimpleNamespace(returncode=9, stdout="")])
def test_asking_for_a_gpu_that_isnt_there_still_stops(monkeypatch, nvidia_smi):
    with pytest.raises(RuntimeError, match="this runtime has no GPU"):
        machine_check(monkeypatch, nvidia_smi, use_gpu=True)


def test_a_gpu_is_named(monkeypatch, capsys):
    machine_check(monkeypatch, lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="GPU 0: T4\n"), use_gpu=True)
    assert capsys.readouterr().out.splitlines()[-1] == "GPU 0: T4"


def fits(monkeypatch, tmp_path, **changes) -> list[tuple[list[str], dict]]:
    """Run the fit cell; each fit's arguments (after the driver) and environment."""
    started = []

    class Popen:
        returncode = 0
        stdout = ()

        def __init__(self, cmd, env, **kw):
            started.append((cmd[2:], env))

        def wait(self):
            pass
    monkeypatch.setattr(subprocess, "Popen", Popen)
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")     # as Colab sets it
    ns = settings(**changes)
    exec(cell("subprocess.Popen"), {**ns, "PYTHONS": dict.fromkeys(ns["MERIDIAN"], "python"), "DRIVER": "driver.py",
                                    "LOGS": tmp_path, "WORK": tmp_path, "subprocess": subprocess})
    return started


def test_every_fit_draws_without_colabs_inline_backend(monkeypatch, tmp_path):
    started = fits(monkeypatch, tmp_path, RUN_LEAKY_2_3=True, RUN_KNOTS_26=True)
    assert [env["MPLBACKEND"] for _, env in started] == ["Agg"] * 4


def test_the_default_run_passes_no_sampler_settings(monkeypatch, tmp_path):
    assert [args for args, _ in fits(monkeypatch, tmp_path)] == [
        ["--label", "meridian_fit"], ["--label", "meridian_2_3"]]


def test_sampler_settings_reach_every_fit(monkeypatch, tmp_path):
    started = fits(monkeypatch, tmp_path, TARGET_ACCEPT=0.95, TUNE=1000, RUN_LEAKY_2_3=True, RUN_KNOTS_26=True)
    assert len(started) == 4
    for args, _ in started:
        assert args[args.index("--target-accept") + 1] == "0.95" and args[args.index("--tune") + 1] == "1000"
    assert "--leaky" in started[2][0] and started[3][0][2:4] == ["--knots", "26"]


@pytest.fixture
def driver():
    spec = importlib.util.spec_from_file_location("fit_meridian_f", EXAMPLE / "fit_meridian_f.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sampling(driver, monkeypatch, *argv) -> dict:
    """The driver's sampling settings for these arguments."""
    seen = {}
    monkeypatch.setattr(driver, "run", lambda args: seen.update(args=args) or 0)
    assert driver.main(["--label", "trial", *argv]) == 0
    config = driver.load_config()
    driver.set_sampling(config, seen["args"])
    return config["sampling"]


def test_the_driver_changes_only_what_is_asked(driver, monkeypatch):
    default = driver.load_config()["sampling"]
    assert sampling(driver, monkeypatch) == default and "target_accept" not in default
    assert sampling(driver, monkeypatch, "--target-accept", "0.95") == {**default, "target_accept": 0.95}
    assert sampling(driver, monkeypatch, "--tune", "1000") == {**default, "n_adapt": 1000}


@pytest.mark.parametrize("argv, says", [
    *[(["--target-accept", v], "must be between 0 and 1") for v in ("95", "1", "0")],
    (["--tune", "0"], "must be at least 1"),
    (["--tune", "1000", "--export-only", "model.binpb"], "--export-only doesn't fit"),
    (["--skip-check", "a launch", "--export-only", "model.binpb"], "--export-only doesn't fit"),
    (["--target-accept", "0.95", "--export-only", "model.binpb"], "--export-only doesn't fit")])
def test_the_driver_refuses_settings_it_cant_use(driver, monkeypatch, capsys, argv, says):
    with pytest.raises(SystemExit):
        sampling(driver, monkeypatch, *argv)
    assert says in capsys.readouterr().err


# ------------------------------------------ the driver checks its data first

@pytest.fixture
def copied(driver, tmp_path, monkeypatch):
    """The example copied elsewhere with its own data, as people do. Meridian
    is replaced: only what comes before and after the fit runs here."""
    folder = tmp_path / "copy"
    (folder / "data").mkdir(parents=True)
    outputs = folder / "outputs"
    config = {**driver.load_config(), "csv_path": str(outputs / "meridian_weekly.csv")}
    (folder / "meridian_f.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.chdir(tmp_path)                 # the driver changes folder; put it back afterwards
    for name, value in (("ROOT", folder), ("F", folder / "data"), ("OUTPUTS", outputs),
                        ("CONFIG", folder / "meridian_f.json")):
        monkeypatch.setattr(driver, name, value)
    fitted = []

    def save(mmm, out):
        (out / "model.binpb").write_bytes(b"m")
        return out / "model.binpb"
    monkeypatch.setattr(driver, "check_fix", lambda *a: fitted.append("scaling") or {"checks": {}})
    monkeypatch.setattr(mx, "fit", lambda config: fitted.append("fit"))
    monkeypatch.setattr(mx, "save_model", save)
    monkeypatch.setattr(mx, "_export", lambda mmm, args, **k: (pathlib.Path(args.out) / "model_info.json").write_text(
        "{}", encoding="utf-8"))

    def run(change, *argv):
        rows = (EXAMPLE.parents[1] / "data" / "business_f" / "weekly.csv").read_text(encoding="utf-8").splitlines()
        (folder / "data" / "weekly.csv").write_text("\n".join(change(rows)) + "\n", encoding="utf-8", newline="")
        return driver.main(["--label", "trial", *argv])
    return types.SimpleNamespace(run=run, fitted=fitted, out=outputs / "trial")


def spike(rows):
    """One week of social spend typed without its decimal point."""
    at = rows[0].split(",").index("social_spend")
    cells = rows[60].split(",")
    cells[at] = str(round(float(cells[at]) * 1000))
    return [*rows[:60], ",".join(cells), *rows[61:]]


def test_the_driver_fits_clean_data(copied):
    assert copied.run(list) == 0 and copied.fitted == ["scaling", "fit"]
    assert "data_check" not in json.loads((copied.out / "model_info.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("change, says", [
    (lambda rows: rows[:60] + rows[61:], "1 geo-week is missing"),
    (spike, "more than all its other weeks there put together")])
def test_the_driver_stops_on_data_a_fit_command_stops_on(copied, change, says):
    with pytest.raises((UserValueError, DataNotReady), match=says):
        copied.run(change)
    assert not copied.fitted


def test_the_driver_saves_the_reason_for_fitting_anyway(copied):
    assert copied.run(spike, "--skip-check", "a launch burst") == 0 and copied.fitted == ["scaling", "fit"]
    record = json.loads((copied.out / "model_info.json").read_text(encoding="utf-8"))["data_check"]
    assert record["reason"] == "a launch burst" and record["problems"][0]["code"] == "spend_spike"


@pytest.mark.parametrize("value", [95, 1, 0, -0.5, "0.95", True, float("nan")])
def test_a_config_with_an_impossible_target_accept_stops_before_the_model_is_built(monkeypatch, value):
    monkeypatch.setattr(mx, "build_model", lambda config: pytest.fail("the model was built"))
    with pytest.raises(mx.UserValueError, match="sampling.target_accept must be a number between 0 and 1"):
        mx.fit({"sampling": {"target_accept": value}})


@pytest.mark.parametrize("asked, passed", [
    ({}, {}), ({"target_accept": 0.95}, {"dual_averaging_kwargs": {"target_accept_prob": 0.95}})])
def test_the_fit_hands_target_accept_to_meridians_step_size_adaptation(monkeypatch, asked, passed):
    """Meridian 2.2 and 2.3 have no target_accept argument: it goes in
    dual_averaging_kwargs. With none asked, the call is what it was."""
    calls = []
    model = types.SimpleNamespace(sample_prior=lambda *a, **k: None, sample_posterior=lambda **k: calls.append(k))
    monkeypatch.setattr(mx, "build_model", lambda config: model)
    assert mx.fit({"sampling": {"n_adapt": 700, "seed": 1, **asked}}) is model
    assert calls == [{"n_chains": 4, "n_adapt": 700, "n_burnin": 500, "n_keep": 1000, "seed": 1, **passed}]


def test_target_accept_works_as_a_static_argument_on_meridians_jax_backend(monkeypatch):
    """Meridian 2.2.2's JAX backend compiles its sampler with
    ``dual_averaging_kwargs`` among jax.jit's static arguments, which must be
    hashable: a plain dict stopped the 2026-12-23 Colab fit. TFP then copies it
    with ``dict(...)``. The stand-in does both, so it needs no JAX; the real
    call is in test_meridian_fit.py (pytest -m meridian)."""
    seen = []

    def sample_posterior(*, dual_averaging_kwargs, **_):
        hash(dual_averaging_kwargs)                       # jax.jit: static arguments are cache keys
        seen.append(dual_averaging_kwargs)
        inner = dict(dual_averaging_kwargs)               # TFP's windowed_adaptive_nuts
        inner.setdefault("target_accept_prob", 0.85)
        assert inner == {"target_accept_prob": 0.95}

    model = types.SimpleNamespace(sample_prior=lambda *a, **k: None, sample_posterior=sample_posterior)
    monkeypatch.setattr(mx, "build_model", lambda config: model)
    for _ in range(2):
        mx.fit({"sampling": {"target_accept": 0.95}})
    first, second = seen
    assert first == second and hash(first) == hash(second)   # the same setting is the same cache key
