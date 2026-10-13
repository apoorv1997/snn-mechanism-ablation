from snnablate.figures import fig_replication, fig_vs_base
from test_analyze import synthetic_runs


def test_figures_render_from_runs(tmp_path):
    runs = synthetic_runs()
    fig_vs_base(runs, tmp_path, key="test")  # synthetic runs only have best-checkpoint results
    fig_replication(runs, runs, runs, tmp_path)
    for name in ("fig_vs_base", "fig_replication"):
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0 and (tmp_path / f"{name}.png").stat().st_size > 0
