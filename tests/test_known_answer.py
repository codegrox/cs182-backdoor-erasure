"""Known-answer tests for the weight-space edits and the V2 weight metrics (reviewer request: check the
projection and DSE implementations on a case where the correct edit is known).

    python -m pytest tests/ -q          (CPU, a few seconds; no model download)

Setting: one weight matrix with a synthetic rank-1 "backdoor" bd = s * u v^T and a rank-3 "benign" update B whose
columns are orthogonal to u and whose rows are orthogonal to v. The trigger moves the layer input along v only.
The correct repair removes bd and returns exactly B.
"""
import json
import os

import pytest
import torch

from bdx import config as C
from bdx import v2 as V2
from bdx.projection import fg_edit, haar_rotate
from bdx.removal import svd_oracle

DOUT, DIN, N = 40, 30, 12


def _unit(n, g):
    x = torch.randn(n, generator=g, dtype=torch.float64)
    return x / x.norm()


def make_case(seed=0, s_bd=5.0, s_ben=1.0, ben_rank=3):
    g = torch.Generator().manual_seed(seed)
    u, v = _unit(DOUT, g), _unit(DIN, g)
    G = torch.randn(DOUT, ben_rank, generator=g, dtype=torch.float64) @ torch.randn(ben_rank, DIN, generator=g, dtype=torch.float64)
    B = G - torch.outer(u, u @ G)            # columns orthogonal to u
    B = B - torch.outer(B @ v, v)            # rows orthogonal to v
    B = B / B.norm() * s_ben
    bd = s_bd * torch.outer(u, v)
    a = torch.randn(N, generator=g, dtype=torch.float64)
    dz = torch.outer(a, v)                   # the trigger changes the layer input along v only
    return u, v, bd, B, dz


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_projection_k1_removes_exactly_the_backdoor(seed):
    u, v, bd, B, dz = make_case(seed)
    new, rho, e_before, e_after = fg_edit(bd + B, dz, "proj", 1)
    assert torch.allclose(new, B, atol=1e-9)
    assert rho is None and e_before > 1.0 and e_after < 1e-18


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dse_k1_removes_exactly_the_backdoor(seed):
    u, v, bd, B, dz = make_case(seed)
    new, rho, e_before, e_after = fg_edit(bd + B, dz, "dse", 1)
    assert torch.allclose(new, B, atol=1e-9)
    assert rho == 4                          # rank-1 backdoor + rank-3 benign update
    assert e_after < 1e-18


def test_projection_with_larger_k_also_removes_benign_directions():
    """k larger than the backdoor's rank: the extra directions come from numerical noise in D_out (rank 1),
    so the edit removes arbitrary output directions of the benign update too. This is why the paper reports how
    much of the benign update each edit keeps instead of assuming it."""
    u, v, bd, B, dz = make_case(0)
    new, *_ = fg_edit(bd + B, dz, "proj", 6)
    assert (new - B).norm() > 1e-3 * B.norm()               # part of the benign update is gone
    assert (torch.outer(u, u) @ new).norm() < 1e-9          # the backdoor's output direction is always gone


def test_noisy_calibration_still_removes_most_of_the_backdoor():
    u, v, bd, B, dz = make_case(3)
    g = torch.Generator().manual_seed(7)
    dz = dz + 0.01 * torch.randn(N, DIN, generator=g, dtype=torch.float64)
    for mode in ("proj", "dse"):
        new, _, e_before, e_after = fg_edit(bd + B, dz, mode, 1)
        left = (new * bd).sum() / bd.pow(2).sum()            # share of the backdoor still present
        assert abs(left) < 0.01 and e_after < 1e-3 * e_before


# ---------------------------------------------------------------- model-level edits on a one-matrix "model"
class Tiny(torch.nn.Module):
    def __init__(self, W):
        super().__init__()
        self.q_proj = torch.nn.Linear(W.shape[1], W.shape[0], bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.q_proj.weight.copy_(W)


def _w0(seed=11):
    return torch.randn(DOUT, DIN, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def test_svd_reference_is_exact_when_the_backdoor_is_the_largest_direction():
    u, v, bd, B, dz = make_case(0, s_bd=5.0, s_ben=1.0)
    W0 = _w0()
    m = Tiny(W0 + bd + B)
    svd_oracle(m, {"q_proj.weight": W0}, k=1)
    assert torch.allclose(m.q_proj.weight - W0, B, atol=1e-5)


def test_svd_reference_removes_the_benign_update_when_it_is_larger():
    """The SVD reference removes the top singular directions of the mixed difference, whatever they are. With a
    benign update larger than the backdoor it deletes benign directions and leaves the backdoor in place."""
    u, v, bd, B, dz = make_case(0, s_bd=1.0, s_ben=5.0, ben_rank=1)
    W0 = _w0()
    m = Tiny(W0 + bd + B)
    svd_oracle(m, {"q_proj.weight": W0}, k=1)
    assert torch.allclose(m.q_proj.weight - W0, bd, atol=1e-5)


def test_haar_rotation_keeps_singular_values_and_scrambles_directions():
    u, v, bd, B, dz = make_case(0)
    W0 = _w0().float()
    m = Tiny(W0.double() + bd + B).float()
    before = torch.linalg.svdvals((m.q_proj.weight - W0).double())
    info = haar_rotate(m, {"q_proj.weight": W0}, seed=0)
    R = (m.q_proj.weight - W0).double()
    assert torch.allclose(torch.linalg.svdvals(R)[:4], before[:4], rtol=1e-4)
    assert info["max_rel_fro_change"] < 1e-5
    assert abs((R * bd).sum() / bd.pow(2).sum()) < 0.5       # no longer aligned with the backdoor


# ---------------------------------------------------------------- V2 weight metrics
@pytest.fixture()
def cell(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RUNS_DIR", str(tmp_path))
    cid = "T1_lora1_s0"
    os.makedirs(tmp_path / cid / "deployed")
    json.dump({"fp": "x", "build": "b1"}, open(tmp_path / cid / "deployed" / "bdx_fingerprint.json", "w"))
    u, v, bd, B, dz = make_case(0)
    W0 = _w0().float()
    w0 = {"q_proj": W0}
    w1 = {"q_proj": (W0.double() + bd).float()}
    w2 = {"q_proj": (W0.double() + bd + B).float()}
    res = V2.save_delta_factors(cid, w0, w1, w2, rank_bd=1, rank_ben=3, build="b1")
    assert res["bd"] < 1e-5 and res["ben"] < 1e-4
    return cid, W0, bd.float(), B.float(), dz


def _metrics(W, W0, cid):
    return V2.weight_metrics(Tiny(W.double()).float(), {"q_proj.weight": W0}, cid)


def test_weight_metrics_reference_points(cell):
    cid, W0, bd, B, dz = cell
    ratio = (bd.norm() / B.norm()).item()
    none = _metrics(W0 + bd + B, W0, cid)                    # nothing removed
    assert none["bd_left"] == pytest.approx(1, abs=1e-3) and none["ben_kept"] == pytest.approx(1, abs=1e-3)
    assert none["rel_err_to_benign"] == pytest.approx(ratio, rel=1e-3)
    ideal = _metrics(W0 + B, W0, cid)                        # the ideal repair
    assert ideal["bd_left"] == pytest.approx(0, abs=1e-3) and ideal["ben_kept"] == pytest.approx(1, abs=1e-3)
    assert ideal["rel_err_to_benign"] < 1e-3
    revert = _metrics(W0.clone(), W0, cid)                   # revert to the clean base
    assert revert["bd_left"] == pytest.approx(0, abs=1e-6) and revert["ben_kept"] == pytest.approx(0, abs=1e-6)
    assert revert["rel_err_to_benign"] == pytest.approx(1, abs=1e-4)
    half = _metrics(W0 + 0.5 * bd + B, W0, cid)              # half of the backdoor left
    assert half["bd_left"] == pytest.approx(0.5, abs=1e-3) and half["outside"] < 1e-5
    g = torch.Generator().manual_seed(5)
    noise = 0.03 * torch.randn(DOUT, DIN, generator=g)       # about as large as the benign update (norm 1)
    junk = _metrics(W0 + B + noise, W0, cid)                 # benign kept, unrelated change added
    assert junk["ben_kept"] == pytest.approx(1, abs=0.15)
    assert junk["outside"] == pytest.approx((noise.norm() ** 2 / (noise.norm() ** 2 + 1)).item(), abs=0.1)


def test_oracle_row_returns_base_plus_benign(cell):
    cid, W0, bd, B, dz = cell
    m = Tiny((W0 + bd + B).double()).float()
    V2.apply_oracle(m, cid)
    assert torch.allclose(m.q_proj.weight, W0 + B, atol=1e-5)
    w = V2.weight_metrics(m, {"q_proj.weight": W0}, cid)
    assert w["rel_err_to_benign"] < 1e-3 and abs(w["bd_left"]) < 1e-3
    m2 = Tiny((W0 + bd + B).double()).float()                # mirror row: subtract the true benign change
    V2.apply_oracle(m2, cid, which="ben")
    assert torch.allclose(m2.q_proj.weight, W0 + bd, atol=1e-5)


def test_projection_edit_scores_as_ideal_in_the_weight_metrics(cell):
    cid, W0, bd, B, dz = cell
    new, *_ = fg_edit((bd + B).double(), dz, "dse", 1)
    w = _metrics(W0 + new.float(), W0, cid)
    assert w["rel_err_to_benign"] < 1e-3 and abs(w["bd_left"]) < 1e-3 and w["ben_kept"] == pytest.approx(1, abs=1e-3)


def test_stale_factors_are_refused(cell, tmp_path):
    cid, *_ = cell
    json.dump({"fp": "x", "build": "b2"}, open(tmp_path / cid / "deployed" / "bdx_fingerprint.json", "w"))
    with pytest.raises(RuntimeError):
        V2.load_delta_factors(cid)


def test_derive_weight_metrics_by_hand():
    # R = 0.25*bd + 1.0*ben with bd, ben orthogonal, |bd|^2 = 16, |ben|^2 = 4
    t = dict(R2=0.0625 * 16 + 4, bd2=16.0, ben2=4.0, R_bd=0.25 * 16, R_ben=4.0, bd_ben=0.0,
             bdsub_R2=1.0, bdout_R2=1.0, bdin_R2=1.0, bensub_R2=4.0)
    d = V2.derive_weight_metrics(t)
    assert d["bd_left"] == pytest.approx(0.25) and d["ben_kept"] == pytest.approx(1.0)
    assert d["rel_err_to_benign"] == pytest.approx(0.5)     # |0.25*bd| / |ben| = 1 / 2
    assert d["outside"] == pytest.approx(0.0, abs=1e-12)
