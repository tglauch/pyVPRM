"""Point sampling of satellite bands at paired geographic coordinates."""

import numpy as np
import pytest
import xarray as xr

from pyVPRM.sat_managers.base_manager import satellite_data_manager


@pytest.fixture
def manager():
    """Two projected scenes with distinct values in each pixel."""
    evi = np.array([[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]])
    dataset = xr.Dataset(
        {
            "evi": (("time", "y", "x"), evi),
            "lswi": (("time", "y", "x"), -evi),
        },
        coords={"time": [0, 8], "x": [0, 100000], "y": [100000, 0]},
    ).rio.write_crs("EPSG:3857")
    return satellite_data_manager(sat_img=dataset)


def test_single_band_returns_numpy_values(manager):
    values = manager.value_at_lonlat(0.8, 0.1, key="evi")

    assert isinstance(values, np.ndarray)
    np.testing.assert_allclose(values, [0.4, 0.8])


@pytest.mark.parametrize("points", [list, np.array])
def test_single_band_samples_coordinate_pairs(manager, points):
    lon = points([0.1, 0.8])
    lat = points([0.1, 0.8])
    selection = {"time": 1}

    band = manager.value_at_lonlat(lon, lat, key="evi", as_array=False, isel=selection)
    assert band.dims == ("z",)
    np.testing.assert_allclose(band.values, [0.7, 0.6])

    values = manager.value_at_lonlat(lon, lat, key="evi", isel=selection)
    all_bands = manager.value_at_lonlat(lon, lat, isel=selection)
    np.testing.assert_allclose(values, band.values)
    np.testing.assert_allclose(all_bands, [[0.7, 0.6], [-0.7, -0.6]])
