from inspect import getmembers, isfunction
import tempfile

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import mlpp_features
from mlpp_features import decorators  # type: ignore
from mlpp_features.decorators import KEEP_STA_COORDS


def _with_long_leadtimes(nwp, n_hours=40):
    """Random data at hourly lead times, so that older runs cover later reftimes."""
    rng = np.random.default_rng(0)
    leadtimes = np.arange(n_hours).astype("timedelta64[h]").astype("timedelta64[ns]")
    ds = nwp.reindex(lead_time=leadtimes)
    for var, da in ds.data_vars.items():
        if "lead_time" in da.dims:
            offset = 280 if "temperature" in var else 1
            ds[var] = (da.dims, offset + 5 * rng.random(da.shape))
    return ds


class TestFeatures:

    pipelines = [obj[1] for obj in getmembers(mlpp_features) if isfunction(obj[1])][1:]
    pipelines = [pipe for pipe in pipelines if not pipe.__name__.startswith("_")]
    pipelines = [pipe for pipe in pipelines if not hasattr(decorators, pipe.__name__)]

    @pytest.fixture(autouse=True)
    def _make_datasets(
        self, nwp_dataset, obs_dataset, terrain_dataset, stations_dataframe
    ):
        self._nwp = nwp_dataset(1e4)
        self._obs = obs_dataset()
        self._terrain = terrain_dataset(1e4)
        self._stations = stations_dataframe()

    @pytest.mark.parametrize("pipeline,", pipelines)
    def test_raise_keyerror(self, pipeline):
        """Test that all features raise a KeyError when called with empty inputs"""
        empty_data = {
            "nwp": xr.Dataset(),
            "terrain": xr.Dataset(),
            "obs": xr.Dataset(),
        }
        with pytest.raises(KeyError):
            pipeline(empty_data, None, None, None)

    @pytest.mark.parametrize("pipeline,", pipelines)
    def test_features(self, pipeline):
        """"""
        data = {
            "nwp": self._nwp,
            "terrain": self._terrain,
            "obs": self._obs,
        }
        stations = self._stations
        reftimes = pd.date_range("2000-01-01T00", "2000-01-01T18", periods=4)
        leadtimes = np.arange(3).astype("timedelta64[h]")
        da = pipeline(data, stations, reftimes, leadtimes)
        assert isinstance(da, xr.DataArray)
        if np.issubdtype(da.dtype, np.number):
            assert da.dtype == "float32"
        if "forecast_reference_time" in da.dims:
            assert all([r in da.forecast_reference_time for r in reftimes])
            assert da.forecast_reference_time.dtype == np.dtype("datetime64[ns]")
        if "lead_time" in da.dims:
            assert all([lead_time in da.lead_time for lead_time in leadtimes])
            assert da.lead_time.dtype == np.dtype("timedelta64[ns]")
        assert "variable" not in da.dims
        assert all([coord in KEEP_STA_COORDS + list(da.dims) for coord in da.coords])
        assert all([dim in da.coords for dim in da.dims])

    @pytest.mark.parametrize("pipeline,", pipelines)
    def test_uses_newest_arrived_run(self, pipeline):
        """The newest run is used only once it has arrived"""
        nwp = _with_long_leadtimes(self._nwp)  # runs at 00, 12 and 00 (+1 day)
        nwp = nwp.assign_coords(
            arrival_time=nwp.forecast_reference_time + np.timedelta64(8, "h")
        )
        leadtimes = np.arange(3).astype("timedelta64[h]")

        def run(nwp, reftime):
            data = {"nwp": nwp, "terrain": self._terrain, "obs": self._obs}
            reftimes = pd.DatetimeIndex([reftime])
            return pipeline(data, self._stations, reftimes, leadtimes)

        # (reftime, position of the newest run that has arrived)
        for reftime, i in [("2000-01-01T14", 0), ("2000-01-01T21", 1)]:
            expected = run(nwp.isel(forecast_reference_time=[i]), reftime)
            xr.testing.assert_equal(run(nwp, reftime), expected)

    def test_wind_from_direction_ensavg_is_circular(self):
        """The mean of 350 and 10 degrees is north, not south"""
        angles = xr.DataArray(np.deg2rad([350.0, 10.0]), dims="realization")
        nwp = self._nwp
        like = nwp["eastward_wind"]
        nwp["eastward_wind"] = (-np.sin(angles) * xr.ones_like(like)).transpose(*like.dims)
        nwp["northward_wind"] = (-np.cos(angles) * xr.ones_like(like)).transpose(*like.dims)
        data = {"nwp": nwp, "terrain": self._terrain, "obs": self._obs}
        reftimes = pd.DatetimeIndex(["2000-01-01T00"])
        leadtimes = np.arange(3).astype("timedelta64[h]")
        da = mlpp_features.wind_from_direction_ensavg(
            data, self._stations, reftimes, leadtimes
        )
        assert da.size > 0
        off_north = np.abs((da + 180) % 360 - 180)
        assert (off_north < 0.01).all()
