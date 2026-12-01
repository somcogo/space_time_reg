import pytest

from stmr.config import Config, parse_cli


def test_unsigned_exponent_is_coerced_to_float(tmp_path):
    # PyYAML loads "1.0e4" (no exponent sign) as a str; from_dict must coerce it.
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("lambda_rl2: 1.0e4\nrecon_scale: 6\n")
    config = Config.from_yaml(cfg_file)
    assert isinstance(config.lambda_rl2, float) and config.lambda_rl2 == 1.0e4
    assert isinstance(config.recon_scale, float)


def test_unknown_key_raises():
    with pytest.raises(ValueError):
        Config.from_dict({"not_a_real_field": 1})


def test_default_yaml_parses():
    config = Config.from_yaml("configs/cmr_tuned_v1.yaml").finalize()
    assert (config.siren_depth, config.siren_dim, config.siren_omega) == (5, 128, 35)
    assert config.mask == "st" and config.factor == 4 and config.slice == 3
    assert config.lambda_rl2 == pytest.approx(1229.1480606146047)
    assert (config.save_visuals, config.save_res) == (False, "lean")  # lean logging by default
    assert (config.mask_shift, config.synth_blur) == (0, "")  # diagnostics off by default


def test_cli_overrides():
    c = parse_cli(["--config", "configs/cmr_tuned_v1.yaml", "--set", "mask=full", "epochs=7",
                   "init_only=true", "synth_flow=analytic", "fixed_motion=gt"])
    assert (c.mask, c.epochs, c.init_only, c.synth_flow, c.fixed_motion) == (
        "full", 7, True, "analytic", "gt")


@pytest.mark.parametrize("kw, match", [
    (dict(mask="kt"), "mask"),
    (dict(save_res="none"), "save_res"),
    (dict(fixed_motion="zero"), "fixed_motion"),
    (dict(fixed_motion="phi.npy"), "fixed_motion"),
    (dict(fixed_motion="gt"), "synth_flow"),
    (dict(time_points=1), "2 frames"),
    (dict(recon_epochs=-1), "recon_epochs"),
    (dict(mask_shift=-1), "mask_shift"),
    (dict(synth_blur="h.npy"), "synth_blur"),
    (dict(learn_recon=False, fixed_motion="identity"), "nothing to learn"),
])
def test_finalize_rejects(kw, match):
    with pytest.raises(ValueError, match=match):
        Config(**kw).finalize()
