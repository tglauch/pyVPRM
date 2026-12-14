"""Preprocess satellite, land-cover, and static ancillary inputs for VPRM."""

import warnings

warnings.filterwarnings("ignore")
import sys
import os
import pathlib
import numpy as np
import pyVPRM
from pyVPRM.sat_managers.base_manager import satellite_data_manager
from pyVPRM.lib.functions import (
    add_corners_to_1d_grid,
    do_lowess_smoothing,
    do_kalman_smoothing,
    make_xesmf_grid,
    to_esmf_grid,
    replace_inf_runs_ignore_nans
)
from pyVPRM.lib.regridding import conservative_regrid
from scipy.ndimage import uniform_filter
from pyproj import Transformer
import copy
from joblib import Parallel, delayed
import xarray as xr
import scipy
import uuid
import time
from scipy.optimize import curve_fit
import pandas as pd
import datetime
from dateutil import parser
from multiprocessing import Process
import rasterio
from astropy.convolution import convolve
from datetime import datetime, timedelta
import yaml
from loguru import logger

regridder_options = dict()
regridder_options["conservative"] = "conserve"


class vprm_preprocessor:
    """Prepare satellite and static spatial inputs for VPRM calculations.

    Parameters
    ----------
    vprm_config_path : str or pathlib.Path
        VPRM vegetation-class configuration file.
    land_cover_map : satellite_data_manager, optional
        Pre-calculated VPRM land-cover fractions.
    verbose : bool, default=False
        Enable verbose processing output.
    n_cpus : int, default=1
        Number of CPUs available to regridding operations.
    flux_tower_instances : list, optional
        Flux-tower data objects used for fitting workflows.
    """

    def __init__(
        self, vprm_config_path, land_cover_map=None, verbose=False, n_cpus=1, flux_tower_instances=None
    ):
        """
        Initialize a class instance

        Parameters:
                land_cover_map (xarray): A pre calculated map with the land cover types
                verbose (bool): Set true for additional output when debugging
                n_cpus: Number of CPUs
                flux_tower_instances: For fitting. Provide a list of flux_tower_instances.

        Returns:
                The lowess smoothed array
        """

        logger.info("Running with pyVPRM version {}".format(pyVPRM.__version__))
        self.sat_imgs = []

        self.set_flux_tower_inst(flux_tower_instances)
        self.n_cpus = n_cpus
        self.counter = 0
        self.fit_params_dict = None

        self.new = True
        self.timestamps = []
        self.t2m = None

        # self.target_shape = None
        
        self.buffer = dict()
        self.buffer["cur_lat"] = None
        self.buffer["cur_lon"] = None
        self.empty_xr_lat_lon_grid = None

        self.land_cover_type = land_cover_map
        self.impervious_surface_area = None
        # land_cover_type: tmin, topt, tmax

        with open(vprm_config_path, "r") as stream:
            try:
                self.vprm_cfg = yaml.safe_load(stream)
            except yaml.YAMLError as exc:
                logger.info(exc)

        self.temp_coefficients = dict()
        self.map_to_vprm_class = dict()
        for key in self.vprm_cfg:
            if "tmin" in self.vprm_cfg[key].keys():
                self.temp_coefficients[self.vprm_cfg[key]["vprm_class"]] = [
                    self.vprm_cfg[key]["tmin"],
                    self.vprm_cfg[key]["topt"],
                    self.vprm_cfg[key]["tmax"],
                    self.vprm_cfg[key]["tlow"],
                ]
            for c in self.vprm_cfg[key]["class_numbers"]:
                self.map_to_vprm_class[c] = self.vprm_cfg[key]["vprm_class"]
        return

    def set_flux_tower_inst(self, flux_tower_instances):
        self.flux_tower_instances = flux_tower_instances
        if self.flux_tower_instances is not None:
            self.lonlats = [i.get_lonlat() for i in flux_tower_instances]
        return
    
    def to_wrf_output(
        self,
        out_grid,
        weights_for_regridder=None,
        regridder_save_path=None,
        driver="xESMF",
        interp_method="conservative",
        n_cpus=None,
        mpi=True,
        logs=False,
    ):
        """
        Generate output in the format that can be used as an input for WRF

            Parameters:
                    out_grid (dict or xarray): Can be either a dictionary with 1D lats and lons
                                               or an xarray dataset
                    weights_for_regridder (str): Weights to be used for regridding to the WRF grid
                    regridder_save_path (str): Save path when generating a new regridder
                    driver (str): Either ESMF_RegridWeightGen or xESMF. When setting to ESMF_RegridWeightGen
                                  the ESMF library is called directly

            Returns:
                    Dictionary with a dictinoary of the WRF input arrays
        """

        import xesmf as xe

        if n_cpus is None:
            n_cpus = self.n_cpus

        src_grid = make_xesmf_grid(self.sat_imgs.sat_img)
        if isinstance(out_grid, dict):
            ds_out = make_xesmf_grid(out_grid)
        else:
            ds_out = out_grid

        if weights_for_regridder is None:
            logger.info(
                "Need to generate the weights for the regridder. This can be very slow and memory intensive"
            )
            if driver == "xESMF":
                regridder = xe.Regridder(src_grid, ds_out, interp_method)
                if regridder_save_path is not None:
                    regridder.to_netcdf(regridder_save_path)
            elif driver == "ESMF_RegridWeightGen":
                if regridder_save_path is None:
                    logger.info(
                        "If you use ESMF_RegridWeightGen, a regridder_save_path needs to be given"
                    )
                    return
                src_temp_path = os.path.join(
                    os.path.dirname(regridder_save_path),
                    "{}.nc".format(str(uuid.uuid4())),
                )
                dest_temp_path = os.path.join(
                    os.path.dirname(regridder_save_path),
                    "{}.nc".format(str(uuid.uuid4())),
                )
                src_grid_esmf = to_esmf_grid(self.sat_imgs.sat_img)
                ds_out_esmf = to_esmf_grid(out_grid)
                src_grid_esmf.to_netcdf(src_temp_path)
                ds_out_esmf.to_netcdf(dest_temp_path)
                exec_str = "ESMF_RegridWeightGen --source {} --destination {} --weight {} -m {} -r --netcdf4 ".format(
                    src_temp_path,
                    dest_temp_path,
                    regridder_save_path,
                    regridder_options[interp_method],
                )
                if mpi is True:
                    exec_str = "mpirun -np {} ".format(n_cpus) + exec_str
                if not logs:
                    exec_str += " --no_log "
                logger.info(exec_str)
                ret = os.system(exec_str)
                if ret != 0:
                    raise RuntimeError(f"ESMF_RegridWeightGen failed (exit code {ret}): {exec_str}")
                
                # --no_log
                # os.remove(src_temp_path)
                # os.remove(dest_temp_path)
                weights_for_regridder = regridder_save_path
            else:
                logger.info("Driver needs to be xESMF or ESMF_RegridWeightGen")
        if weights_for_regridder is not None:
            regridder = xe.Regridder(
                src_grid,
                ds_out,
                interp_method,
                weights=weights_for_regridder,
                reuse_weights=True,
            )
        veg_inds = np.unique(
            [self.map_to_vprm_class[i] for i in self.map_to_vprm_class.keys()]
        )
        veg_inds = np.array(veg_inds, dtype=np.int32)
        dims = [i for i in list(ds_out.dims.mapping.keys()) if "_b" not in i]
        lcm = regridder(self.land_cover_type.sat_img)
        lcm = lcm.to_dataset(name="vegetation_fraction_map")
        lcm = lcm.rename({"y": "south_north", "x": "west_east"})
        day_of_the_year = np.array(
            self.sat_imgs.sat_img[self.time_key].values, dtype=np.int32
        )
        day_of_the_year += 1 - day_of_the_year[0]
        kys = len(self.sat_imgs.sat_img[self.time_key].values)
        final_array = []
        for ky in range(kys):
            sub_array = []
            for v in veg_inds:
                tres = self.sat_imgs.sat_img.isel({self.time_key: ky})["evi"].where(
                    self.land_cover_type.sat_img.sel({"vprm_classes": v}) > 0, np.nan
                )
                sub_array.append(regridder(tres.values, skipna=True))
            final_array.append(sub_array)
        out_dims = ["vprm_classes", "time"]
        out_dims.extend(dims)
        ds_t_evi = copy.deepcopy(ds_out)
        ds_t_evi = ds_t_evi.assign({"evi": (out_dims, np.moveaxis(final_array, 0, 1))})
        ds_t_evi = ds_t_evi.assign_coords({"time": day_of_the_year})
        ds_t_evi = ds_t_evi.assign_coords({"vprm_classes": veg_inds})
        ds_t_evi = ds_t_evi.rename({"y": "south_north", "x": "west_east"})

        final_array = []
        for ky in range(kys):
            sub_array = []
            for v in veg_inds:
                tres = self.sat_imgs.sat_img.isel({self.time_key: ky})["lswi"].where(
                    self.land_cover_type.sat_img.sel({"vprm_classes": v}) > 0, np.nan
                )
                sub_array.append(regridder(tres.values, skipna=True))
            final_array.append(sub_array)
        ds_t_lswi = copy.deepcopy(ds_out)
        ds_t_lswi = ds_t_lswi.assign(
            {"lswi": (out_dims, np.moveaxis(final_array, 0, 1))}
        )
        ds_t_lswi = ds_t_lswi.assign_coords({"time": day_of_the_year})
        ds_t_lswi = ds_t_lswi.assign_coords({"vprm_classes": veg_inds})
        ds_t_lswi = ds_t_lswi.rename({"y": "south_north", "x": "west_east"})

        out_dims = ["vprm_classes"]
        out_dims.extend(dims)
        ds_t_max_evi = copy.deepcopy(ds_out)
        ds_t_max_evi = ds_t_max_evi.assign(
            {"evi_max": (out_dims, np.nanmax(ds_t_evi["evi"], axis=1))}
        )
        ds_t_max_evi = ds_t_max_evi.assign_coords({"vprm_classes": veg_inds})
        ds_t_max_evi = ds_t_max_evi.rename({"y": "south_north", "x": "west_east"})

        ds_t_min_evi = copy.deepcopy(ds_out)
        ds_t_min_evi = ds_t_min_evi.assign(
            {"evi_min": (out_dims, np.nanmin(ds_t_evi["evi"], axis=1))}
        )
        ds_t_min_evi = ds_t_min_evi.assign_coords({"vprm_classes": veg_inds})
        ds_t_min_evi = ds_t_min_evi.rename({"y": "south_north", "x": "west_east"})

        ds_t_max_lswi = copy.deepcopy(ds_out)
        ds_t_max_lswi = ds_t_max_lswi.assign(
            {"lswi_max": (out_dims, np.nanmax(ds_t_lswi["lswi"], axis=1))}
        )
        ds_t_max_lswi = ds_t_max_lswi.assign_coords({"vprm_classes": veg_inds})
        ds_t_max_lswi = ds_t_max_lswi.rename({"y": "south_north", "x": "west_east"})

        ds_t_min_lswi = copy.deepcopy(ds_out)
        ds_t_min_lswi = ds_t_min_lswi.assign(
            {"lswi_min": (out_dims, np.nanmin(ds_t_lswi["lswi"], axis=1))}
        )
        ds_t_min_lswi = ds_t_min_lswi.assign_coords({"vprm_classes": veg_inds})
        ds_t_min_lswi = ds_t_min_lswi.rename({"y": "south_north", "x": "west_east"})

        ret_dict = {
            "lswi": ds_t_lswi,
            "evi": ds_t_evi,
            "veg_fraction": lcm,
            "lswi_max": ds_t_max_lswi,
            "lswi_min": ds_t_min_lswi,
            "evi_max": ds_t_max_evi,
            "evi_min": ds_t_min_evi,
        }
        
        veg_classes_def = 'VPRM class definition: '
        for k in self.vprm_cfg.keys():
            veg_classes_def += '{} {}, '.format(self.vprm_cfg[k]['vprm_class'], k)
        veg_classes_def = veg_classes_def[:-2]
        
        for key in ret_dict.keys():
            ret_dict[key] = ret_dict[key].assign_attrs(
                title="VPRM input data for WRF: {}".format(key),
                # MODIS_version = '061',
                software_version=pyVPRM.__version__,
                software_github="https://github.com/tglauch/pyVPRM",
                author="Dr. Theo Glauch",
                institution1="Heidelberg University",
                institution2="Deutsches Zentrum für Luft- und Raumfahrt (DLR)",
                contact="theo.glauch@dlr.de",
                date_created=str(datetime.now()),
                comment=veg_classes_def,
            )
        return ret_dict

    def add_sat_img(
        self,
        handler,
        b_nir=None,
        b_red=None,
        b_blue=None,
        b_swir=None,
        b_red_edge=None,
        drop_bands=False,
        which_evi=None,
        add_ndvi=False,
        satellite_indices=None,
        timestamp_key=None,
        mask_bad_pixels=True,
        mask_clouds=True,
        mask_snow=True,
        mask_water=True,
        mask_non_vegetated=False,
    ):
        """
        Add a new satellite image and calculate EVI and LSWI if desired

            Parameters:
                    handler (satellite_data_manager): The satellite image
                    b_nir (str): Name of the near-infrared band
                    b_red (str): Name of the red band
                    b_blue (str): Name of the blue band
                    b_swir (str): Name of the short-wave infrared band
                    drop_bands (bool): If True drop the raw band information after
                                       calculation of EVI and LSWI. Saves memory.
                                       Can also be a list of keys to drop.
                    which_evi (str): Either evi or evi2. evi2 does not need a blue band.
                    timestamp_key (float): satellite data key containing a timestamp for each
                                           single pixel - to be used with lowess

            Returns:
                    None
        """

        if not isinstance(handler, satellite_data_manager):
            logger.info(
                "Satellite image needs to bet an object of the satellite_data_manager class"
            )
            return
            
        satellite_indices = [] if satellite_indices is None else list(satellite_indices)
        if which_evi is not None:
            satellite_indices.append(which_evi)
        if add_ndvi:
            satellite_indices.append('ndvi')
        self.satellite_indices = satellite_indices
        
        bands_to_mask = []
        bands = [b_nir, b_red, b_blue, b_swir, b_red_edge]  
        for btm in bands:
            if btm is not None:
                bands_to_mask.append(btm)
        if mask_bad_pixels:
            if bands_to_mask == []:
                handler.mask_bad_pixels()
            else:
                handler.mask_bad_pixels(bands_to_mask)
        for sat_ind in self.satellite_indices:
            if sat_ind == 'ndvi':
               handler.add_ndvi(nir=b_nir, red=b_red) 
            elif sat_ind == 'evi':
               handler.add_evi(nir=b_nir, red=b_red, blue=b_blue)        
            elif sat_ind == 'lswi':
                handler.add_lswi(nir=b_nir, swir=b_swir)
            elif sat_ind == 'evi2':
                handler.add_evi2(nir=b_nir, red=b_red)
            elif sat_ind == 'ndwi':
                handler.add_ndwi(nir=b_nir, swir=b_red)  
            elif sat_ind == 'ndre':
                handler.add_ndre(nir=b_nir, red=b_red_edge)  
            elif sat_ind == 'nirv':
                handler.add_nirv(nir=b_nir, red=b_red)
            else:
                print('No function implemented for {}'.format(sat_ind))
            
        if timestamp_key is not None:
            handler.sat_img = handler.sat_img.rename({timestamp_key: "timestamps"})

        bands_to_mask = copy.deepcopy(self.satellite_indices)
        for btm in [b_nir, b_red, b_blue, b_swir]:
            if btm is not None:
                bands_to_mask.append(btm)
        if mask_snow:
            if bands_to_mask == []:
                handler.mask_snow()
            else:
                handler.mask_snow(bands_to_mask)
        if mask_water:
            if bands_to_mask == []:
                handler.mask_water()
            else:
                handler.mask_water(bands_to_mask)
        if mask_non_vegetated:
            if bands_to_mask == []:
                handler.mask_non_vegetated()
            else:
                handler.mask_non_vegetated(bands_to_mask)
        if mask_clouds:
            if bands_to_mask == []:
                handler.mask_clouds()
            else:
                handler.mask_clouds(bands_to_mask)
        if drop_bands:
            if isinstance(drop_bands, list):
                drop_keys = drop_bands
                handler.sat_img = handler.sat_img.drop(drop_keys)
            else:
                handler.drop_bands()
        self.sat_imgs.append(handler)
        return

    def smearing(self, keys, kernel, sat_img=None, lonlats=None):
        """
        By default performs a spatial smearing on the list of pre-loaded satellite images.
        If sat_img is given the smearing is performed on that specific image.

            Parameters:
                    kernel (tuple): The extension of the spatial smoothing
                    lonlats (str): If given the smearing is only performed at the
                                   given lats and lons
                    keys (list): keys for the smoothign of the satellite images
            Returns:
                    None
        """

        if isinstance(kernel, tuple):
            arsz = int(3 * np.max(kernel))
            kernel = np.expand_dims(
                np.ones(shape=kernel) / np.sum(np.ones(shape=kernel)), 0
            )
        else:
            kernel = np.expand_dims(kernel.array, 0)
            arsz = int(3 * np.max(np.shape(kernel)))
        if lonlats is None:
            for key in keys:
                self.sat_imgs.sat_img[key][:, :] = convolve(
                    self.sat_imgs.sat_img[key].values[:, :, :],
                    kernel=kernel,
                    preserve_nan=True,
                )
        else:
            t = Transformer.from_crs(
                "+proj=longlat +datum=WGS84", self.sat_imgs.sat_img.rio.crs
            )
            xs = self.sat_imgs.sat_img.coords["x"].values
            ys = self.sat_imgs.sat_img.coords["y"].values
            for ll in lonlats:
                x, y = t.transform(ll[0], ll[1])
                x_ind = np.argmin(np.abs(x - xs))
                y_ind = np.argmin(np.abs(y - ys))
                arsz = 3 # Hard Coded. Means only 3 by 3 pixes around the lonlat location are smoothed
                for key in keys:
                    logger.info(key)
                    self.sat_imgs.sat_img[key][
                        :, y_ind - arsz : y_ind + arsz, x_ind - arsz : x_ind + arsz
                    ] = convolve(
                        self.sat_imgs.sat_img[key][
                            :, y_ind - arsz : y_ind + arsz, x_ind - arsz : x_ind + arsz
                        ],
                        kernel=kernel,
                        preserve_nan=True,
                    )
        return

    def reduce_along_lat_lon(self):
        self.sat_imgs.reduce_along_lon_lat(
            lon=[i[0] for i in self.lonlats],
            lat=[i[1] for i in self.lonlats],
            new_dim_name="site_names",
            interp_method="nearest",
        )
        self.sat_imgs.sat_img = self.sat_imgs.sat_img.assign_coords(
            {"site_names": [i.get_site_name() for i in self.flux_tower_instances]}
        )

    def sort_and_merge_by_timestamp(self, min_length_snow_period=21): 
        """
        Called after adding the satellite images with 'add_sat_img'. Sorts the satellite
        images by timestamp and merges everything to one satellite_data_manager.

            Parameters:
            min_length_snow_period defines how long a period should be until gaps are 
            filled to stabilize lowess fits
            Returns:
                    None
        """
        if self.flux_tower_instances is None:
            x_time_y = 0
            for h in self.sat_imgs:
                size_dict = dict(h.sat_img.sizes)
                prod = np.prod([size_dict[i] for i in size_dict.keys()])
                if prod > x_time_y:
                    biggest = h
                    x_time_y = prod
            self.prototype_satellite_manager = copy.deepcopy(biggest)
            keys = list(self.prototype_satellite_manager.sat_img.keys())
            self.prototype_satellite_manager.sat_img = self.prototype_satellite_manager.sat_img.drop(keys)
        #  for h in self.sat_imgs:
        #      h.sat_img = h.sat_img.rio.reproject_match(self.prototype_satellite_manager.sat_img, nodata=np.nan)
        else:
            self.prototype_satellite_manager = copy.deepcopy(self.sat_imgs[0])
            keys = list(self.prototype_satellite_manager.sat_img.keys())
            self.prototype_satellite_manager.sat_img = self.prototype_satellite_manager.sat_img.drop(keys)

    
        concatenated = xr.concat([k.sat_img for k in self.sat_imgs], "time")
        concatenated = concatenated.sortby(concatenated.time)
        day = concatenated["time"].dt.floor("D")
        if day.to_index().duplicated().any():
            n_before = concatenated.sizes["time"]
            concatenated = concatenated.assign_coords(time=day)
            concatenated = concatenated.groupby("time").mean(skipna=True)  # was .first(skipna=True)
            logger.info(
                "sort_and_merge_by_timestamp: merged same-day scenes (%d -> %d calendar days)",
                n_before,
                concatenated.sizes["time"],
            )
            if "time" in self.prototype_satellite_manager.sat_img.dims:
                self.prototype_satellite_manager.sat_img = (
                    self.prototype_satellite_manager.sat_img.drop_dims("time").assign_coords(
                        time=concatenated["time"]
                    )
                )
     
        self.sat_imgs = satellite_data_manager(sat_img=concatenated)
        self.timestamps = self.sat_imgs.sat_img.time
        self.timestamps = np.array(
            [pd.Timestamp(i).to_pydatetime() for i in self.timestamps.values]
        )
        self.timestamp_start = self.timestamps[0]
        self.timestamp_end = self.timestamps[-1]
        self.tot_num_days = (self.timestamp_end - self.timestamp_start).days
        logger.info(
            "Loaded data from {} to {}".format(self.timestamp_start, self.timestamp_end)
        )
        day_steps = [i.days for i in (self.timestamps - self.timestamp_start)]
        self.sat_imgs.sat_img = self.sat_imgs.sat_img.assign_coords({"time": day_steps})
        self.prototype_satellite_manager.sat_img = self.prototype_satellite_manager.sat_img.assign_coords(
            {"time": day_steps}
        )

        if "timestamps" in list(self.sat_imgs.sat_img.keys()):
            tismp = np.round(
                np.array(
                    (
                        self.sat_imgs.sat_img["timestamps"].values
                        - np.datetime64(self.timestamp_start)
                    )
                    / np.timedelta64(1, "D"),
                    dtype=float,
                )
            )
            dims = list(self.sat_imgs.sat_img.data_vars["timestamps"].dims)
            self.sat_imgs.sat_img = self.sat_imgs.sat_img.assign(
                {"timestamps": (dims, tismp)}
            )
        self.time_key = "time"

        if min_length_snow_period is not None:
            N = int(min_length_snow_period / np.diff(self.sat_imgs.sat_img['time']).mean())
            for sat_ind in self.satellite_indices:
                self.sat_imgs.sat_img[sat_ind] = replace_inf_runs_ignore_nans(self.sat_imgs.sat_img[sat_ind],
                                                                            N = N,
                                                                            time_dim = self.time_key)
        else:
            for sat_ind in self.satellite_indices:
                da = self.sat_imgs.sat_img[sat_ind]
                self.sat_imgs.sat_img[sat_ind] = da.where(np.isfinite(da))
        return

    def forward_fill_satellite_indices(self, keys=("evi", "lswi"), max_age_days=None):
        """Forward-fill missing satellite-index values along composite time.

        Parameters
        ----------
        keys : sequence of str, default=("evi", "lswi")
            Satellite-index variables to fill. Each must use the current
            ``time_key`` dimension.
        max_age_days : float, optional
            Maximum permitted age in days of a carried-forward observation.
            Values with no earlier valid observation, or whose earlier value
            exceeds this age, remain missing. ``None`` permits an unlimited
            forward fill.

        Returns
        -------
        None
            Selected index variables are updated in :attr:`sat_imgs`.

        Raises
        ------
        ValueError
            If ``max_age_days`` is negative or a requested index is absent.

        Notes
        -----
        ``sort_and_merge_by_timestamp`` represents composite time as elapsed
        days from the first image. Call this method after merging satellite
        images and before calculating index-derived VPRM statistics.
        """
        if max_age_days is not None and max_age_days < 0:
            raise ValueError("max_age_days must be non-negative or None.")

        satellite_dataset = self.sat_imgs.sat_img
        time_values = satellite_dataset[self.time_key]
        for key in keys:
            if key not in satellite_dataset:
                raise ValueError("Satellite index is unavailable: {}.".format(key))
            index_values = satellite_dataset[key]
            filled_values = index_values.ffill(dim=self.time_key)
            if max_age_days is not None:
                last_valid_time = xr.where(
                    index_values.notnull(), time_values, np.nan
                ).ffill(dim=self.time_key)
                filled_values = filled_values.where(
                    (time_values - last_valid_time) <= max_age_days
                )
            satellite_dataset[key] = filled_values
        return

    def clip_to_box(self, sat_to_crop):
        bounds = sat_to_crop.sat_img.rio.bounds()
        self.sat_imgs.sat_img = self.sat_imgs.sat_img.rio.clip_box(
            bounds[0], bounds[1], bounds[2], bounds[3]
        )
        keys = list(self.sat_imgs.sat_img.keys())
        self.prototype_satellite_manager = satellite_data_manager(
            sat_img=self.sat_imgs.sat_img.drop(keys)
        )
        return

    def add_land_cover_map(
        self,
        land_cover_map,
        var_name="band_1",
        save_path=None,
        filter_size=None,
        mode="fractional",
        regridder_save_path=None,
        n_cpus=None,
        mpi=True,
        logs=False,
    ):
        """
        Add the land cover map. Either use a pre-calculated one or do the calculation on the fly.

            Parameters:
                    land_cover_map (str or satimg instance): The input land cover map.
                                                             If string, assume it's a pre-generated map
                    var_name (str): Name of the land_cover_band in the xarray dataset
                    save_path (str): Path to save the map. Can be useful for re-using
                    filter_size (int): Number of pixels from which the land cover type is aggregated.
            Returns:
                    None
        """

        if n_cpus is None:
            n_cpus = self.n_cpus
        if isinstance(land_cover_map, str):
            logger.info("Load pre-generated land cover map: {}".format(land_cover_map))
            self.land_cover_type = satellite_data_manager(sat_img=land_cover_map)
            # The `else` branch below always produces a DataArray (via
            # xr.concat(..., dim="vprm_classes")). Loading a previously-saved map
            # from a netCDF path here can come back as a Dataset instead, since
            # DataArray -> to_netcdf() -> open_dataset() round-tripping wraps it
            # in a Dataset container with the DataArray as its one data variable.
            # Downstream code (e.g. to_wrf_output's `lcm.to_dataset(name=...)`)
            # assumes sat_img is always a DataArray - normalize here so both
            # branches produce the same type.
            if isinstance(self.land_cover_type.sat_img, xr.Dataset):
                data_vars = list(self.land_cover_type.sat_img.data_vars)
                if len(data_vars) != 1:
                    raise ValueError(
                        f"Expected exactly one data variable in the saved land cover "
                        f"map at {land_cover_map}, found {data_vars} - can't "
                        f"unambiguously convert this back to a DataArray."
                    )
                self.land_cover_type.sat_img = self.land_cover_type.sat_img[data_vars[0]]
        else:
            logger.info("Generating satellite data compatible land cover map")

            for key in self.map_to_vprm_class.keys():
                land_cover_map.sat_img[var_name] = xr.where(
                    land_cover_map.sat_img[var_name] == key,
                    self.map_to_vprm_class[key],
                    land_cover_map.sat_img[var_name],
                )
            # land_cover_map.sat_img[var_name].values[land_cover_map.sat_img[var_name].values==key] = self.map_to_vprm_class[key]

            import xesmf as xe

            veg_inds = np.unique(
                [self.map_to_vprm_class[i] for i in self.map_to_vprm_class.keys()]
            )
            if not os.path.exists(regridder_save_path):
                src_grid = to_esmf_grid(land_cover_map.sat_img)
                ds_out = to_esmf_grid(self.sat_imgs.sat_img)
                src_temp_path = os.path.join(
                    os.path.dirname(regridder_save_path),
                    "{}.nc".format(str(uuid.uuid4())),
                )
                dest_temp_path = os.path.join(
                    os.path.dirname(regridder_save_path),
                    "{}.nc".format(str(uuid.uuid4())),
                )
                src_grid.to_netcdf(src_temp_path)
                ds_out.to_netcdf(dest_temp_path)
                logger.debug(f"wrote source regridder: {src_temp_path}")
                logger.debug(f"wrote dest regridder: {dest_temp_path}")
                exec_str = (
                    "ESMF_RegridWeightGen --source {} --destination {} "
                    "--weight {} -m conserve -r --netcdf4 --ignore_unmapped"
                ).format(src_temp_path, dest_temp_path, regridder_save_path)
                if mpi is True:
                    exec_str = "mpirun -np {} ".format(n_cpus) + exec_str
                if not logs:
                    exec_str += " --no_log "
                logger.info("Run: {}".format(exec_str))
                os.system(exec_str)
                os.remove(src_temp_path)
                os.remove(dest_temp_path)
            grid1_xesmf = make_xesmf_grid(land_cover_map.sat_img)
            grid2_xesmf = make_xesmf_grid(self.sat_imgs.sat_img)
            for i in veg_inds:
                land_cover_map.sat_img["veg_{}".format(i)] = (
                    ["y", "x"],
                    xr.where(
                        land_cover_map.sat_img[var_name].values == i, 1.0, 0.0
                    ),
                )
            regridder = xe.Regridder(
                grid1_xesmf,
                grid2_xesmf,
                "conservative",
                weights=regridder_save_path,
                reuse_weights=True,
            )
            handler = regridder(land_cover_map.sat_img)
            handler = handler.assign_coords(
                {
                    "x": self.sat_imgs.sat_img.coords["x"].values,
                    "y": self.sat_imgs.sat_img.coords["y"].values,
                }
            )
            self.land_cover_type = satellite_data_manager(sat_img=handler)

            self.land_cover_type.sat_img = self.land_cover_type.sat_img.drop_vars(
                [var_name]
            )
            var_list = list(dict(self.land_cover_type.sat_img.data_vars.dtypes).keys())
            self.land_cover_type.sat_img = xr.concat(
                [self.land_cover_type.sat_img[var] for var in var_list],
                dim="vprm_classes",
            )
            self.land_cover_type.sat_img = self.land_cover_type.sat_img.assign_coords(
                {"vprm_classes": [int(c.split("_")[1]) for c in list(var_list)]}
            )
            if save_path is not None:
                self.land_cover_type.save(save_path)
        return

    def add_fractional_land_cover_map(
        self,
        fractions,
        class_mapping,
        class_dim="land_cover_class",
        source_name=None,
    ):
        """Map pre-apportioned source-class fractions to VPRM fractions.

        Parameters
        ----------
        fractions : xarray.DataArray
            Fractional land-cover coverage on the VPRM satellite grid. The
            array must have dimensions ``class_dim``, ``y``, and ``x`` and
            values from zero to one.
        class_mapping : dict
            Mapping from values along ``class_dim`` to integer VPRM class
            identifiers. Contributions assigned to the same VPRM class are
            summed.
        class_dim : str, default="land_cover_class"
            Dimension containing source land-cover class identifiers.
        source_name : str, optional
            Human-readable source product name recorded in output metadata.

        Returns
        -------
        None
            Mapped fractional VPRM classes are stored in
            :attr:`land_cover_type` without regridding.

        Raises
        ------
        TypeError
            If ``fractions`` is not an :class:`xarray.DataArray`.
        ValueError
            If fractions are not on the satellite grid, lie outside the
            fractional range, or contain unmapped source classes.
        """
        if not isinstance(fractions, xr.DataArray):
            raise TypeError("fractions must be an xarray.DataArray.")
        required_dims = {class_dim, "y", "x"}
        if not required_dims.issubset(fractions.dims):
            raise ValueError(
                "fractions must contain dimensions {}.".format(
                    ", ".join(sorted(required_dims))
                )
            )
        if self.sat_imgs is None or not hasattr(self.sat_imgs, "sat_img"):
            raise ValueError("Satellite imagery must be added before land-cover fractions.")

        target_grid = self.sat_imgs.sat_img
        for coordinate in ("x", "y"):
            if coordinate not in target_grid.coords or not np.array_equal(
                fractions.coords[coordinate].values,
                target_grid.coords[coordinate].values,
            ):
                raise ValueError(
                    "fractions must use the same {} coordinates as the satellite grid.".format(
                        coordinate
                    )
                )
        if fractions.rio.crs != target_grid.rio.crs:
            raise ValueError("fractions must use the same CRS as the satellite grid.")

        minimum = fractions.min(skipna=True).item()
        maximum = fractions.max(skipna=True).item()
        if minimum < -1e-6 or maximum > 1.0 + 1e-6:
            raise ValueError("fractions must contain values between zero and one.")

        source_classes = fractions.coords[class_dim].values.tolist()
        missing_classes = [
            source_class
            for source_class in source_classes
            if source_class not in class_mapping
        ]
        if missing_classes:
            raise ValueError(
                "class_mapping is missing source classes: {}.".format(
                    ", ".join(str(value) for value in missing_classes)
                )
            )

        vprm_classes = np.array(
            sorted({int(class_mapping[source_class]) for source_class in source_classes}),
            dtype=np.int32,
        )
        mapped_fractions = []
        for vprm_class in vprm_classes:
            source_class_values = [
                source_class
                for source_class in source_classes
                if int(class_mapping[source_class]) == vprm_class
            ]
            mapped_fractions.append(
                fractions.sel({class_dim: source_class_values}).sum(class_dim)
            )
        mapped_fractions = xr.concat(mapped_fractions, dim="vprm_classes")
        mapped_fractions = mapped_fractions.assign_coords(vprm_classes=vprm_classes)
        mapped_fractions.name = "vprm_fraction"
        mapped_fractions.attrs.update(
            {
                "long_name": "fractional VPRM land-cover coverage",
                "source_class_dimension": class_dim,
            }
        )
        if source_name is not None:
            mapped_fractions.attrs["source_product"] = source_name
        mapped_fractions = mapped_fractions.rio.write_crs(target_grid.rio.crs)
        mapped_fractions = mapped_fractions.rio.write_transform(
            target_grid.rio.transform(recalc=False)
        )
        self.land_cover_type = satellite_data_manager(sat_img=mapped_fractions)
        return

    def add_impervious_surface_area(
        self,
        impervious_surface_area,
        var_name="impervious_surface_percentage",
        regridder_save_path=None,
        n_cpus=None,
        mpi=True,
        logs=False,
        max_source_cells=None,
    ):
        """Conservatively regrid an impervious-surface field to the satellite grid.
 
        Parameters
        ----------
        impervious_surface_area : satellite_data_manager
            Loaded and spatially cropped continuous impervious-surface data.
            ``var_name`` must hold percentages from 0 to 100.
        var_name : str, default="impervious_surface_percentage"
            Name of the impervious-surface percentage variable.
        regridder_save_path : str or pathlib.Path
            Grid-specific path for conservative ESMF regridding weights.
        n_cpus : int, optional
            Number of MPI processes used while generating weights. Defaults to
            :attr:`n_cpus`.
        mpi : bool, default=True
            Use ``mpirun`` when generating new ESMF weights.
        logs : bool, default=False
            Preserve ESMF log files when generating weights.
        max_source_cells : int, optional
            Maximum source cells in one ESMF invocation. Larger regular source
            grids are split into disjoint y-axis partitions and their
            conservative destination contributions are summed.
 
        Returns
        -------
        None
            The regridded percentage field is stored in
            :attr:`impervious_surface_area` on the VPRM satellite grid.
 
        Raises
        ------
        TypeError
            If the supplied data are not managed by
            :class:`satellite_data_manager`.
        ValueError
            If the requested variable or weight-cache path is missing.
        RuntimeError
            If ESMF weight generation fails.
        """
        if not isinstance(impervious_surface_area, satellite_data_manager):
            raise TypeError(
                "impervious_surface_area must be a satellite_data_manager instance."
            )
        if var_name not in impervious_surface_area.sat_img:
            raise ValueError(
                "Impervious-surface data do not contain {!r}.".format(var_name)
            )
        if regridder_save_path is None:
            raise ValueError("regridder_save_path is required for ISA regridding.")
 
        if n_cpus is None:
            n_cpus = self.n_cpus
        regridded = conservative_regrid(
            impervious_surface_area.sat_img[[var_name]],
            self.sat_imgs.sat_img,
            weight_path=regridder_save_path,
            source_mask=impervious_surface_area.sat_img[var_name] > 0,
            max_source_cells=max_source_cells,
            n_cpus=n_cpus,
            mpi=mpi,
            logs=logs,
        )
        regridded[var_name].attrs.update(
            {
                "long_name": "area-weighted percent impervious surface",
                "units": "percent",
                "source_product": type(impervious_surface_area).__name__,
            }
        )
        self.impervious_surface_area = satellite_data_manager(sat_img=regridded)
        return

    def calc_min_max_evi_lswi(self):
        """
        Calculate the minimim and maximum EVI and LSWI
            Parameters:
                    None
            Returns:
                    None
        """
        self.max_lswi = copy.deepcopy(self.prototype_satellite_manager)
        self.min_lswi = copy.deepcopy(self.prototype_satellite_manager)
        self.min_max_evi = copy.deepcopy(self.prototype_satellite_manager)
        shortcut = self.sat_imgs.sat_img
        # if self.flux_tower_instances is None:
        
        self.min_max_evi.sat_img["min_evi"] = shortcut["evi"].min(
            self.time_key, skipna=True
        )
        self.min_max_evi.sat_img["max_evi"] = shortcut["evi"].max(
            self.time_key, skipna=True
        )
        # Set growing season threshold to 20% of the difference between max and min value. This should be studied in more detail
        # self.max_lswi.sat_img['growing_season_th'] = shortcut['evi'].min(self.time_key, skipna=True)  + 0.3 * ( shortcut['evi'].max(self.time_key, skipna=True) - shortcut['evi'].min(self.time_key, skipna=True))
        self.min_max_evi.sat_img["th"] = shortcut["evi"].min(
            self.time_key, skipna=True
        ) + 0.55 * (
            shortcut["evi"].max(self.time_key, skipna=True)
            - shortcut["evi"].min(self.time_key, skipna=True)
        )

        th = self.min_max_evi.sat_img["th"]
        
        lswi_masked = shortcut["lswi"].where(shortcut["evi"] > th)
        
        self.min_lswi.sat_img["min_lswi"] = lswi_masked.min(self.time_key, skipna=True)
        self.max_lswi.sat_img["max_lswi"] = lswi_masked.max(self.time_key, skipna=True)
        return

    def _resolve_xvals(self, times):
        """
        Shared parsing of the `times` argument used by both lowess() and
        kalman(), turning it into `xvals` - a list of integer day-offsets
        (from self.timestamp_start) at which the smoothed output should be
        evaluated.
 
        Accepts:
            - a pandas DatetimeIndex or plain list of datetimes: converted
              to day-offsets; entries outside [timestamp_start,
              timestamp_end] are dropped with a warning, since smoothing
              can't reliably extrapolate beyond the data it was given.
            - the string "daily": every day in the inclusive range
              [0, tot_num_days].
            - None / False (the default for kalman()/lowess() respectively):
              falls back to the satellite images' own native time values.
 
        Returns:
                list[int]: day-offsets to evaluate the smoothed curve at.
        """
        if isinstance(times, pd.core.indexes.datetimes.DatetimeIndex):
            times = list(times)
 
        if isinstance(times, list):
            times = np.array(sorted(times))
            if (times[-1] > self.timestamp_end) | (times[0] < self.timestamp_start):
                logger.info(
                    "You have provied some timestamps that are not covered from satellite images.\
                They will be ignored in the following, to avoid unreliable results"
                )
            times = times[
                (times <= self.timestamp_end) & (times >= self.timestamp_start)
            ]
            xvals = [
                int(
                    np.round(
                        (i - self.timestamp_start).total_seconds() / (24 * 60 * 60)
                    )
                )
                for i in times
            ]
        elif isinstance(times, str):
            if times == "daily":
                xvals = list(np.arange(self.tot_num_days + 1))
            else:
                logger.info("{} is not a valid str for times".format(times))
                return
        else:
            xvals = self.sat_imgs.sat_img["time"]
        logger.info("Smoothing timestamps {}".format(xvals))
        return xvals
 
    def _smooth(self, keys, smoother, times, lonlats, n_cpus, smooth_all, needs_full_grid):
        """
        Shared implementation behind lowess() and kalman(). The two public
        methods differ only in *which* per-column smoothing function they
        use and that function's own keyword arguments (wrapped into
        `smoother`, a uniform `(array, timestamps, xvals) -> smoothed_array`
        callable) - materializing the dask-backed data, resolving the
        requested output timestamps, iterating over the flux-tower / full-
        grid cases, and assigning the final 'time_gap_filled' coordinate
 
            Parameters:
                    keys (list): variable names in self.sat_imgs.sat_img to smooth.
                    smoother (callable): (array, timestamps, xvals) -> smoothed array;
                            built by lowess()/kalman() as a closure over their own params.
                    times: see _resolve_xvals.
                    lonlats: if given, restrict smoothing to specific points (not
                            currently implemented - the time dimension changes through
                            smoothing, so crop the satellite image to the desired area
                            first, then smooth the full crop instead).
                    n_cpus (int or None): parallel workers for the full-grid case;
                            defaults to self.n_cpus.
                    smooth_all (bool): if True, smooth every pixel even when
                            flux_tower_instances are set (normally, when flux towers
                            are given, only their site locations are smoothed).
                    needs_full_grid (bool): True if `smoother`'s underlying function
                            (like do_kalman_smoothing) always returns the *full*
                            native [0, tot_num_days] daily grid regardless of the
                            requested xvals subset, requiring an extra trailing
                            `.sel()` down to xvals; False if it already returns
                            exactly at xvals (like do_lowess_smoothing), making
                            that trailing `.sel()` a harmless no-op.
 
            Returns:
                    None
        """
        from dask.diagnostics import ProgressBar
        with ProgressBar():
            self.sat_imgs.sat_img = self.sat_imgs.sat_img.compute()
 
        n_cpus = n_cpus if n_cpus is not None else self.n_cpus
        xvals = self._resolve_xvals(times)
        has_pixel_timestamps = "timestamps" in list(self.sat_imgs.sat_img.data_vars)
 
        if (self.flux_tower_instances is not None) and (smooth_all is False):  # If flux tower sites are given
            for key in keys:
                per_site = []
                for site in self.sat_imgs.sat_img.site_names.values:
                    site_ds = self.sat_imgs.sat_img.sel(site_names=site)
                    ts = (
                        site_ds["timestamps"].values if has_pixel_timestamps
                        else self.sat_imgs.sat_img["time"].values
                    )
                    per_site.append(smoother(site_ds[key].values, ts, xvals))
                self.sat_imgs.sat_img = self.sat_imgs.sat_img.assign(
                    {key: (["time_gap_filled", "site_names"], np.array(per_site).T)}
                )
 
        elif lonlats is None:  # If smoothing the entire array
            for key in keys:
                def _smooth_pixel(i, key=key):
                    ts = (
                        self.sat_imgs.sat_img["timestamps"][:, :, i].values if has_pixel_timestamps
                        else self.sat_imgs.sat_img["time"].values
                    )
                    return smoother(self.sat_imgs.sat_img[key][:, :, i].values, ts, xvals)
 
                results = Parallel(n_jobs=n_cpus, max_nbytes=None)(
                    delayed(_smooth_pixel)(i) for i in range(len(self.sat_imgs.sat_img.x.values))
                )
                self.sat_imgs.sat_img = self.sat_imgs.sat_img.assign(
                    {key: (["time_gap_filled", "y", "x"], np.array(results).T)}
                )
 
        else:
            logger.info(
                "Not implemented. Originally had a function to smooth only at "
                "specific lat/long. That doesn't make sense anymore, because the "
                "time dimension will change through lowess/kalman smoothing. If "
                "this is your plan then try to crop the sat image first and then "
                "do the smoothing."
            )
            return
 
        self.time_key = "time_gap_filled"
        # kalman's underlying smoother has no xvals argument - it always
        # returns the full [0, tot_num_days] daily grid, so the coordinate
        # we assign here must match THAT length, then we subset down to the
        # actually-requested xvals. lowess's underlying smoother already
        # returns exactly len(xvals) values matching xvals directly, so
        # this assign+select is a safe no-op for it (selecting the same
        # values already assigned)
        native_grid = list(np.arange(self.tot_num_days + 1)) if needs_full_grid else list(xvals)
        self.sat_imgs.sat_img = self.sat_imgs.sat_img.assign_coords({"time_gap_filled": native_grid})
        self.sat_imgs.sat_img = self.sat_imgs.sat_img.sel({"time_gap_filled": list(xvals)})
        return
 
    def lowess(self, keys, lonlats=None, times=False, frac=0.25, it=3,
               n_cpus=None, smooth_all=False):
        """
        Performs the lowess smoothing
 
            Parameters:
                    keys (list): variable names in self.sat_imgs.sat_img to smooth.
                    lonlats (str): If given the smearing is only performed at the
                                   given lats and lons (not currently implemented -
                                   see _smooth).
                    times: "daily", an explicit list/DatetimeIndex of timestamps,
                           or False to use the satellite images' own native times.
                    frac (float): LOWESS smoothing fraction (see do_lowess_smoothing).
                    it (int): LOWESS robustifying iterations.
                    n_cpus (int or None): parallel workers; defaults to self.n_cpus.
                    smooth_all (bool): smooth every pixel even if flux towers are set.
            Returns:
                    None
        """
        def smoother(array, timestamps, xvals):
            return do_lowess_smoothing(array, timestamps=timestamps, xvals=xvals, frac=frac, it=it)
 
        return self._smooth(keys, smoother, times=times, lonlats=lonlats, n_cpus=n_cpus,
                             smooth_all=smooth_all, needs_full_grid=False)
 
    def kalman(self, keys, times=None, 
               transition_covariance=0.01,
               observation_covariance=0.05,
               lonlats=None, n_cpus=None, smooth_all=False):
        """
        Performs the Kalman smoothing
 
            Parameters:
                    keys (list): variable names in self.sat_imgs.sat_img to smooth.
                    times: "daily", an explicit list/DatetimeIndex of timestamps,
                           or None to use the satellite images' own native times.
                    transition_covariance (float): Kalman filter process noise.
                    observation_covariance (float): Kalman filter observation noise.
                    lonlats (str): If given the smearing is only performed at the
                                   given lats and lons (not currently implemented -
                                   see _smooth).
                    n_cpus (int or None): parallel workers; defaults to self.n_cpus.
                    smooth_all (bool): smooth every pixel even if flux towers are set.
            Returns:
                    None
        """
        def smoother(array, timestamps, xvals):
            return do_kalman_smoothing(array, timestamps=timestamps,
                                        transition_covariance=transition_covariance,
                                        observation_covariance=observation_covariance,
                                        day_range=(0, self.tot_num_days))
 
        return self._smooth(keys, smoother, times=times, lonlats=lonlats, n_cpus=n_cpus,
                             smooth_all=smooth_all, needs_full_grid=True)

 

    def clip_values(self, key, min_val, max_val, to_nan=False):
        """
        Clip a satellite index variable to [min_val, max_val].
    
        Parameters:
                key (str): variable name in self.sat_imgs.sat_img to clip
                min_val, max_val (float): clip bounds
                to_nan (bool): if True, values outside the range become NaN
                               instead of being clamped to the nearest bound
        """
        da = self.sat_imgs.sat_img[key]
        if to_nan:
            self.sat_imgs.sat_img[key] = da.where((da >= min_val) & (da <= max_val))
        else:
            self.sat_imgs.sat_img[key] = da.clip(min=min_val, max=max_val)
        return

    def clip_non_finite(self, data_var, val, sel):
        """
        Replace non-finite (inf/-inf/NaN... actually only non-finite, NaN passes
        np.isfinite as False too - double check this is intended) values of
        data_var at selection `sel` with a fixed value.
    
        Parameters:
                data_var (str): variable name in self.sat_imgs.sat_img
                val (float): replacement value for non-finite entries
                sel (dict or indexer): passed to .loc[] to select the region to fix
        """
        t = self.sat_imgs.sat_img[data_var].loc[sel].values
        t[~np.isfinite(t)] = val
        self.sat_imgs.sat_img[data_var].loc[sel] = t
        return

    def get_current_timestamp(self):
        return self.timestamps[self.counter]

    def get_evi(self, lon=None, lat=None, site_name=None):
        """
        Get EVI for the current satellite image (see self.counter)

            Parameters:
                    lon (float): longitude
                    lat (float): latitude
            Returns:
                    EVI array
        """

        # if (self.new is False) & ('evi' in self.buffer.keys()):
        #     return self.buffer['evi']
        if site_name is not None:
            self.buffer["evi"] = float(
                self.sat_imgs.sat_img.sel(site_names=site_name).isel(
                    {self.time_key: self.counter}
                )["evi"]
            )
        elif lon is not None:
            self.buffer["evi"] = self.sat_imgs.value_at_lonlat(
                lon, lat, as_array=False, key="evi", isel={self.time_key: self.counter}
            )
        else:
            self.buffer["evi"] = self.sat_imgs.sat_img["evi"].isel(
                {self.time_key: self.counter}
            )
        return self.buffer["evi"]

    def get_lswi(self, lon=None, lat=None, site_name=None):
        """
        Get LSWI for the current satellite image (see self.counter)

            Parameters:
                    lon (float): longitude
                    lat (float): latitude
            Returns:
                    LSWI array
        """

        # if (self.new is False) & ('lswi' in self.buffer.keys()):
        #     return self.buffer['lswi']
        if site_name is not None:
            self.buffer["lswi"] = float(
                self.sat_imgs.sat_img.sel(site_names=site_name).isel(
                    {self.time_key: self.counter}
                )["lswi"]
            )
        elif lon is not None:
            self.buffer["lswi"] = self.sat_imgs.value_at_lonlat(
                lon, lat, as_array=False, key="lswi", isel={self.time_key: self.counter}
            )
        else:
            self.buffer["lswi"] = self.sat_imgs.sat_img["lswi"].isel(
                {self.time_key: self.counter}
            )
        return self.buffer["lswi"]

    def get_sat_img_values_from_key(self, key, lon=None, lat=None, counter_range=None):
        """
        Get EVI for the current satellite image (see self.counter)

            Parameters:
                    lon (float): longitude
                    lat (float): latitude
            Returns:
                    EVI array
        """

        if self.new is False:
            return self.buffer[key]
        if counter_range is None:
            select_dict = {self.time_key: self.counter}
        else:
            select_dict = {self.time_key: counter_range}

        if lon is not None:
            self.buffer[key] = self.sat_imgs.value_at_lonlat(
                lon, lat, as_array=False, key=key, isel=select_dict
            ).values.flatten()
        else:
            self.buffer[key] = self.sat_imgs.sat_img[key].isel(select_dict)
        return self.buffer[key]

    def get_sat_img_values_for_all_keys(self, lon=None, lat=None, counter_range=None):
        """
        Get EVI for the current satellite image (see self.counter)

            Parameters:
                    lon (float): longitude
                    lat (float): latitude
            Returns:
                    EVI array
        """

        if self.new is False:
            return self.buffer["all_sat_keys"]

        if counter_range is None:
            select_dict = {self.time_key: self.counter}
        else:
            select_dict = {self.time_key: counter_range}

        if lon is not None:
            self.buffer["all_sat_keys"] = self.sat_imgs.value_at_lonlat(
                lon, lat, as_array=True, isel=select_dict
            )
        else:
            self.buffer["all_sat_keys"] = self.sat_imgs.sat_img.isel(select_dict)
        return self.buffer["all_sat_keys"]

    def _set_sat_img_counter(self, datetime_utc):
        days_after_first_image = (
            datetime_utc - self.timestamp_start
        ).total_seconds() / (24 * 60 * 60)
        # Calculate a list of time differences between the xarray time and the datetime_utc both with respect to timestamp_start. 
        # Take the index (argmin) with smallest difference 
        counter_new = np.argmin(
            np.abs(self.sat_imgs.sat_img[self.time_key].values - days_after_first_image)
        ) 
        if (days_after_first_image < 0) | (
            days_after_first_image > self.sat_imgs.sat_img[self.time_key][-1]
        ):
            # logger.info('No data for {}'.format(datetime_utc))
            self.counter = 0
            return False
        elif counter_new != self.counter:
            self.new = True
            self.counter = counter_new
            return
        else:
            self.new = False
            return  # Still same satellite image

    def _set_empty_xr_lat_lon_grid(self):
        src_x = self.prototype_satellite_manager.sat_img.coords["x"].values
        src_y = self.prototype_satellite_manager.sat_img.coords["y"].values
        X, Y = np.meshgrid(src_x, src_y)
        t = Transformer.from_crs(
            self.prototype_satellite_manager.sat_img.rio.crs, "+proj=longlat +datum=WGS84"
        )
        x_long, y_lat = t.transform(X, Y)
        self.empty_xr_lat_lon_grid = xr.Dataset(
            {
                "lon": (["y", "x"], x_long, {"units": "degrees_east"}),
                "lat": (["y", "x"], y_lat, {"units": "degrees_north"}),
            }
        )
        self.empty_xr_lat_lon_grid = self.empty_xr_lat_lon_grid.set_coords(["lon", "lat"])
        return

    def save(self, save_path):
        """
        Save the LSWI and EVI satellite image. ToDo
        """
        self.sat_imgs.save(save_path)
        return

    def is_disjoint(self, this_sat_img):
        """
        Check whether this_sat_img's spatial bounds are disjoint from (do not
        overlap) the currently loaded prototype satellite image.
    
        Parameters:
                this_sat_img (satellite_data_manager): image to test against
    
        Returns:
                bool: True if the two images share no spatial overlap
        """
        bounds = self.prototype_satellite_manager.sat_img.rio.transform_bounds(
            this_sat_img.sat_img.rio.crs
        )
        dj = rasterio.coords.disjoint_bounds(bounds, this_sat_img.sat_img.rio.bounds())
        return dj

    def add_vprm_insts(self, vprm_insts, allow_reproject=True):
        """Merge compatible VPRM preprocessors, including static ISA fields.

        Parameters
        ----------
        vprm_insts : list[vprm_preprocessor]
            Preprocessors whose spatial products will be tiled onto this
            instance.
        allow_reproject : bool, default=True
            Reproject satellite data before merging when necessary.

        Returns
        -------
        None
            Satellite, land-cover, and impervious-surface products are merged
            in place when present.
        """
        if isinstance(self.sat_imgs, satellite_data_manager):
            self.sat_imgs.add_tile(
                [v.sat_imgs for v in vprm_insts], reproject=allow_reproject
            )
            keys = list(self.sat_imgs.sat_img.keys())
            self.prototype_satellite_manager = satellite_data_manager(
                sat_img=self.sat_imgs.sat_img.drop(keys)
            )

        if self.land_cover_type is not None:
            self.land_cover_type.add_tile(
                [v.land_cover_type for v in vprm_insts], reproject=False
            )
        if self.impervious_surface_area is not None:
            self.impervious_surface_area.add_tile(
                [
                    v.impervious_surface_area
                    for v in vprm_insts
                    if v.impervious_surface_area is not None
                ],
                reproject=False,
            )
