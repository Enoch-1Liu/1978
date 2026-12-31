import numpy as np

from analysis.markov_tax import run_phase4_study


def test_phase4_markov_pipeline_smoke():
    results = run_phase4_study(num_matches=30, match_len=25, seed=7)
    assert set(results.keys()) == {"fake_turn_on", "fake_turn_off", "no_trading"}

    for r in results.values():
        assert r.P.shape == (4, 4)
        # Rows must sum to 1
        assert np.allclose(r.P.sum(axis=1), 1.0, atol=1e-9)
        # Stationary distribution must sum to 1 and be non-negative
        assert np.isclose(r.stationary.sum(), 1.0, atol=1e-9)
        assert (r.stationary > 0).all()
        # Ergodic chain: 0 <= |lambda_2| < 1
        assert 0.0 <= r.lambda_2 < 1.0
        # MFPT must be finite and positive
        assert np.isfinite(r.mfpt).all()
        assert (r.mfpt > 0).all()

    # Fake turn ON must reduce average tax vs. Fake turn OFF
    assert results["fake_turn_on"].avg_tax < results["fake_turn_off"].avg_tax
    assert results["fake_turn_on"].fake_turn_rate > 0.0
    assert results["fake_turn_off"].fake_turn_rate == 0.0