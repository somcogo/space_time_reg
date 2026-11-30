"""res.pt contents: save_res='lean' keeps only what the run produced (and what fixed_motion /
synth_flow read back), 'full' also the reproducible inputs that heart_vis needs."""
import pytest
import torch

from stmr.config import Config
from stmr.data.fft_utils import MaskedFT
from stmr.state import EvalInputs, Inputs, LossOutputs, ModelOutputs, RegistrationResult
from stmr.utils.log_and_save import final_res, init_res

T, H, W = 3, 4, 5
INPUT_KEYS = {"recon_init", "zero_filled", "gt_im", "gt_phi", "fixed", "mask"}


def _run():
    im = lambda: torch.randn(T, 2, H, W)  # noqa: E731
    inputs = Inputs(im(), im(), MaskedFT(torch.ones(T, 2, H, W, dtype=torch.bool)), [-1, H, W, 2])
    eval_inputs = EvalInputs(im(), im(), im(), torch.randn(T - 1, H * W, 2))
    mo = ModelOutputs(torch.randn(T - 1, H * W, 2), torch.randn(T - 1, H * W, 2), None)
    output = RegistrationResult(mo, LossOutputs({}, torch.randn(T - 1, 1, H, W)), im(),
                                {"w": torch.zeros(1)}, 7, [{"epoch": 0, "metrics": {"a": 1.0}}])
    return inputs, eval_inputs, output


@pytest.mark.parametrize("save_res", ["lean", "full"])
def test_final_res_keys(save_res):
    config = Config(device="cpu", save_res=save_res).finalize()
    inputs, eval_inputs, output = _run()
    res = final_res(config, output, inputs, eval_inputs, {"metrics": {"m": 0.5}})
    # what fixed_motion=<res.pt> / synth_flow=<res.pt> and the summaries read is always there
    assert torch.equal(res["phi"], output.model_outputs.abs_phi)
    assert torch.equal(res["moving"], output.best_moving)
    assert res["final_metrics"] == {"m": 0.5} and res["epoch"] == 7 and res["save_res"] == save_res
    extra = INPUT_KEYS | {"vel", "moved_img_space"}
    if save_res == "lean":
        assert not extra & set(res)
    else:
        assert extra <= set(res) and torch.equal(res["gt_im"], eval_inputs.gt_im)


@pytest.mark.parametrize("save_res", ["lean", "full"])
def test_init_res_keeps_the_init(save_res):
    config = Config(device="cpu", save_res=save_res).finalize()
    inputs, eval_inputs, _ = _run()
    res = init_res(config, inputs, eval_inputs, {"m": 0.5})
    assert torch.equal(res["recon_init"], eval_inputs.init_recon) and res["metrics"] == {"m": 0.5}
    assert (INPUT_KEYS - {"recon_init"} <= set(res)) == (save_res == "full")
