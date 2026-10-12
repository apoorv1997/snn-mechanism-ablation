import pytest

from snnablate.config import Config, load_config, parse_variant


def test_variant_round_trip():
    for spec in ["base", "M1", "M2", "M3", "M1+M2", "M1+M3", "M2+M3", "M1+M2+M3", "M1P", "M3P", "M2+SR"]:
        cfg = load_config(variant=spec)
        assert cfg.variant == spec


def test_placebo_turns_mechanism_on():
    assert parse_variant("M3P") == {"m3": True, "m3_placebo": True}


def test_spike_reg_token():
    assert parse_variant("M2+SR") == {"m2": True, "spike_reg": True}


def test_unknown_token_rejected():
    with pytest.raises(ValueError):
        parse_variant("M4")


def test_yaml_and_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("hidden: 128\nval_speakers: [1, 2]\n")
    cfg = load_config(path, "M2", ["lr=0.01", "val_speakers=5,6", "m3_direction=-1"])
    assert (cfg.hidden, cfg.lr, cfg.val_speakers, cfg.m3_direction, cfg.m2) == (128, 0.01, [5, 6], -1, True)


def test_unknown_yaml_key_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("hiden: 128\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_bins():
    assert Config().n_bins == 120
