"""Optional real-encoder smoke test; requires a local audio path and OPERA checkpoint."""

import os

import pytest


_AUDIO_PATH = os.environ.get("RESPIRAMFM_INTEGRATION_AUDIO")


@pytest.mark.skipif(not _AUDIO_PATH, reason="set RESPIRAMFM_INTEGRATION_AUDIO to run against OPERA-CT")
def test_opera_ct_accepts_all_three_temporal_resolutions():
    from RespFeatureExtractor.multiscale import MultiScaleOperaExtractor

    extractor = MultiScaleOperaExtractor()
    features = extractor.extract(_AUDIO_PATH, device=None)

    assert len(features) == 3
    assert all(feature.shape == (768,) for feature in features)
