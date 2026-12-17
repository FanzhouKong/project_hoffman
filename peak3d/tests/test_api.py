"""peak3d.api: the library entry points give what the command line writes."""
import argparse

import pandas as pd
import pytest

from peak3d import api, pipeline
from peak3d.demo import write_demo


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return write_demo(tmp_path_factory.mktemp("api_demo"))


def test_pick_file_equals_the_command_line_pick(demo, tmp_path):
    args = argparse.Namespace(cores=1, min_score=0.5, keep_rejected=True, polarity=None, model=None, set=[])
    pipeline.pick_files([demo / "demo1.mzML"], tmp_path / "out", args)
    cli = pd.read_csv(tmp_path / "out" / "features" / "demo1.tsv", sep="\t")
    r = api.pick_file(demo / "demo1.mzML", min_score=0.5, keep_rejected=True)
    assert len(r.features) == len(cli) > 100
    for col in ("mz", "rt", "height", "area", "snr", "score"):
        assert r.features[col].to_numpy() == pytest.approx(cli[col].to_numpy(), rel=1e-5), col
    assert list(r.features["flags"].fillna("")) == list(cli["flags"].fillna(""))
    assert r.rejected is not None and "reason" in r.rejected
    assert r.cloud.n_scans == 800 and r.params.fwhm_med > 0
    assert {"parse", "estimate", "pick", "features"} <= set(r.timings)


def test_pick_file_without_rejected_and_with_ms2(demo):
    from peak3d.ms2 import Collector
    spectra = Collector()
    r = api.pick_file(demo / "demo2.mzML", ms2=spectra)
    assert r.rejected is None and len(r.features) > 100 and len(spectra) > 0


def test_pick_file_refuses_a_polarity_the_file_does_not_have(demo):
    with pytest.raises(Exception):
        api.pick_file(demo / "demo1.mzML", polarity="neg")
