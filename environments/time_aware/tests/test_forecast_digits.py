"""time-forecast arm (Oct 30): digit-token targets and the expected pinball loss (prime-rl venv, CPU)."""

import math
import types

import pytest

traj = pytest.importorskip("prime_rl.orchestrator.trajectories")
if not hasattr(traj, "_digit_forecast_targets"):
    pytest.skip("prime-rl without the time-forecast patch", allow_module_level=True)
torch = pytest.importorskip("torch")


def test_digit_targets_and_rl_mask():
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    text = ("<tool_call>\n<function=run_job>\n<parameter=command>\npython3 x.py\n</parameter>\n"
            "<parameter=low_exp>\n2\n</parameter>\n<parameter=high_exp>\n4\n</parameter>\n</function>\n</tool_call>")
    ids = tok.encode(text, add_special_tokens=False)
    ctx = types.SimpleNamespace(token_ids=[1, 2, 3], mask=[False] * 3, sampled=False, timestamp=0.0)
    turn = types.SimpleNamespace(token_ids=ids, mask=[True] * len(ids), sampled=True, timestamp=1.0)
    y = math.log2(11.0)
    trace = types.SimpleNamespace(nodes=[ctx, turn], info={"exp_forecasts": [[1.5, 2, 4, y]]})
    mask = [m for nd in (ctx, turn) for m in nd.mask]
    rows, digits = traj._digit_forecast_targets(trace, types.SimpleNamespace(nodes=[ctx, turn]), mask)
    assert len(rows) == 2 and len(digits) == 2
    lo_pos, hi_pos = sorted(digits)
    assert tok.decode([ids[lo_pos - 3]]) == "2" and tok.decode([ids[hi_pos - 3]]) == "4"
    assert rows[0] == [float(lo_pos - 1), y, 0.1, 1.0] and rows[1] == [float(hi_pos - 1), y, 0.9, 1.0]
    # a refused job (y None) still masks the digits but adds no rows
    trace.info["exp_forecasts"] = [[1.5, 2, 4, None]]
    rows, digits = traj._digit_forecast_targets(trace, types.SimpleNamespace(nodes=[ctx, turn]), mask)
    assert rows is None and len(digits) == 2


def test_digit_pinball_loss_moves_mass_to_the_quantile():
    from prime_rl.trainer.rl.aux_time import DigitPinballLoss

    torch.manual_seed(0)
    vocab, d = 20, 32

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Linear(d, d)
            self.norm = torch.nn.Identity()

        def forward(self, x):
            return self.norm(self.body(x))

    lm = LM()
    model = types.SimpleNamespace(lm_head=torch.nn.Linear(d, vocab, bias=False))
    model.lm_head.weight.requires_grad_(False)
    loss_fn = DigitPinballLoss(model, lm, weight=1.0, digit_ids=list(range(10, 19)), device="cpu")
    x = torch.randn(1, 4, d)
    y = 5.0                                 # true log2 minutes: the 90% quantile of a point mass is 5
    rows = torch.tensor([[1, y, 0.9, 1], [2, y, 0.1, 1]], dtype=torch.float64)
    opt = torch.optim.Adam(lm.parameters(), lr=0.05)
    lm(x)
    first = float(loss_fn.loss({"aux_time": rows}, scale=2.0))
    for _ in range(300):
        lm(x)
        loss = loss_fn.loss({"aux_time": rows}, scale=2.0)
        opt.zero_grad(); loss.backward(); opt.step()
    m = loss_fn.step(None)
    with torch.no_grad():
        h = lm(x)[0]
        p = torch.softmax(h[[1, 2]] @ model.lm_head.weight[10:19].t(), -1)
    k = torch.arange(9.0)
    assert abs(float((p[0] * k).sum()) - 5) < 0.5 and abs(float((p[1] * k).sum()) - 5) < 0.5  # both quantiles of a point mass
    lm(x)
    assert float(loss_fn.loss({"aux_time": rows}, scale=2.0)) < 0.25 * first
    assert m["aux_time/n/low"] == 301 and m["aux_time/digit_mass/high"] > 0.5  # accumulated since the last step
