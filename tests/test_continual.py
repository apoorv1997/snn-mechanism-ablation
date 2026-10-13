import numpy as np
import pytest

from snnablate.config import load_config
from snnablate.continual import forgetting, run, task_classes
from test_data import write_fake_shd


@pytest.fixture
def tiny_shd(tmp_path):
    rng = np.random.default_rng(0)
    def recs(n):
        return [(np.sort(rng.uniform(0, 1.1, 50)), rng.integers(0, 700, 50)) for _ in range(n)]
    write_fake_shd(tmp_path / "shd_train.h5", recs(80), np.tile(np.arange(20), 4), np.tile([0, 1, 3, 10], 20))
    write_fake_shd(tmp_path / "shd_test.h5", recs(40), np.tile(np.arange(20), 2), [4, 5] * 20)
    return tmp_path


def test_tasks_partition_the_classes():
    t = task_classes(601, 5)
    assert len(t) == 5 and sorted(c for task in t for c in task) == list(range(20))


def test_forgetting_by_hand():
    R = np.array([[0.9, 0.1], [0.4, 0.8]])
    assert forgetting(R) == pytest.approx(0.5)


@pytest.mark.parametrize("variant", ["base", "M3", "M3P"])
def test_continual_run(tiny_shd, variant):
    cfg = load_config(None, variant, [f"data_dir={tiny_shd}", "hidden=8", "batch_size=8", "seed=601"])
    res = run(cfg, n_tasks=5, epochs_per_task=1, out_dir=None, log=lambda *_: None)
    Rc, Rt = np.array(res["R_class_il"]), np.array(res["R_task_il"])
    assert Rc.shape == Rt.shape == (5, 5) and np.all(Rt >= Rc - 1e-9)
