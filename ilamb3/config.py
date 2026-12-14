"""Configuration for ilamb3"""

import contextlib
import copy
import os
import warnings
from pathlib import Path
from typing import Any

import yaml

import ilamb3.compare.neighborhood as iln
import ilamb3.regions as reg

defaults = {
    "regions": [None],
    "prefer_regional_quantiles": False,
    "quantile_database": "quantiles/quantiles_Whittaker_cmip5v6.parquet",
    "quantile_threshold": 70,
    "use_uncertainty": True,
    "model_name_facets": ["source_id", "member_id", "grid_label"],
    "group_name_facets": None,
    "plot_central_longitude": 0,
    "comparison_groupby": ["source_id", "member_id", "grid_label"],
    "use_cached_results": False,
    "figure_dpi": 100,
    "debug_mode": False,
    "run_mode": "interactive",  # for internal use
    "label_colors": {},
    "region_sources": [],
    "global_region": None,  # which region label to we use for 'everything'
    "site_extraction": {
        "method": "closest",
        "window_half_width": 2.0,
        "window_shape": "circle",
        "scale_width_by_grid_resolution": 2.0,  # Can also be None to disable
    },
    "default_open_kwargs": dict(
        data_vars="minimal",
        coords="minimal",
        compat="override",
        chunks="auto",
    ),
}


class Config(dict):
    """A global configuration object used in the package."""

    def __init__(self, filename: Path | None = None, **kwargs):
        if filename is not None:
            self.filename = Path(filename)
        elif "ILAMB3_CONFIGURATION" in os.environ:
            self.filename = Path(os.environ["ILAMB3_CONFIGURATION"])
        else:
            self.filename = Path.home() / ".config/ilamb3/conf.yaml"
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        self.reload_all()
        self.temp = None
        super().__init__(**kwargs)

    def __repr__(self):
        return yaml.dump(dict(self))

    def reset(self):
        """Return to defaults."""
        self.clear()
        self.update(copy.deepcopy(defaults))

    def save(self, filename: Path | None = None):
        """Save current configuration to file as YAML."""
        filename = filename or self.filename
        filename.parent.mkdir(parents=True, exist_ok=True)
        with open(filename, "w") as f:
            yaml.dump(dict(self), f)

    @contextlib.contextmanager
    def _unset(self, temp):
        yield
        self.clear()
        self.update(temp)

    def set(
        self,
        *,
        build_dir: str | None = None,
        regions: list[str] | None = None,
        prefer_regional_quantiles: bool | None = None,
        use_uncertainty: bool | None = None,
        model_name_facets: list[str] | None = None,
        group_name_facets: list[str] | None = None,
        plot_central_longitude: float | None = None,
        comparison_groupby: list[str] | None = None,
        use_cached_results: bool | None = None,
        figure_dpi: int | None = None,
        debug_mode: bool | None = None,
        label_colors: dict[str, list[float]] | None = None,
        global_region: str | None = None,
        site_extraction: dict[str, Any] | None = None,
    ):
        """Change ilamb3 configuration options."""
        temp = copy.deepcopy(self)
        if build_dir is not None:
            self["build_dir"] = str(build_dir)
        if regions is not None:
            ilamb_regions = reg.Regions()
            does_not_exist = set(regions) - set(ilamb_regions._regions) - set([None])
            if does_not_exist:
                raise ValueError(
                    f"Cannot run ILAMB over these regions {list(does_not_exist)} which are not registered in our system {list(ilamb_regions._regions)}"
                )
            self["regions"] = regions
        if prefer_regional_quantiles is not None:
            self["prefer_regional_quantiles"] = bool(prefer_regional_quantiles)
        if use_uncertainty is not None:
            self["use_uncertainty"] = bool(use_uncertainty)
        if model_name_facets is not None:
            self["model_name_facets"] = model_name_facets
        if group_name_facets is not None:
            if not isinstance(group_name_facets, list):
                group_name_facets = [group_name_facets]
            self["group_name_facets"] = group_name_facets
        if plot_central_longitude is not None:
            self["plot_central_longitude"] = float(plot_central_longitude)
        if comparison_groupby is not None:
            self["comparison_groupby"] = comparison_groupby
        if use_cached_results is not None:
            self["use_cached_results"] = bool(use_cached_results)
        if figure_dpi is not None:
            self["figure_dpi"] = int(figure_dpi)
        if debug_mode is not None:
            self["debug_mode"] = bool(debug_mode)
        if label_colors is not None:
            assert isinstance(label_colors, dict)
            self["label_colors"].update(label_colors)
        # This could cause a bug. If you set a region and then change your mind
        # and want to change it back to None, you can't. But if you just always
        # set it to None, you may erase the region someone has set and just
        # didn't provide in the arguments.
        if global_region is not None:
            ilamb_regions = reg.Regions()
            does_not_exist = (
                set([global_region]) - set(ilamb_regions._regions) - set([None])
            )
            if does_not_exist:
                raise ValueError(
                    f"Cannot set {global_region=} because it is not registerd in our system: {list(ilamb_regions._regions)}"
                )
            self["global_region"] = global_region
        if site_extraction is not None:
            for key, value in site_extraction.items():
                if key not in self["site_extraction"]:
                    warnings.warn(
                        f"Setting an unknown option, {key=} not in {list(self['site_extraction'].keys())}"
                    )
                if key == "method" and value not in iln.SITE_EXTRACT:
                    raise ValueError(
                        f"Attempting to set an unknown site extraction method {value=} not in {list(iln.SITE_EXTRACT.keys())}"
                    )
                self["site_extraction"][key] = value
        return self._unset(temp)

    def __getitem__(self, item):
        if item in self:
            return super().__getitem__(item)
        elif item in defaults:
            return defaults[item]
        else:
            raise KeyError(item)

    def get(self, key, default=None):
        if key in self:
            return super().__getitem__(key)
        return default

    def reload_all(self):
        self.reset()
        self.load()

    def load(self, filename: Path | None = None):
        """Update global config from YAML file or default file if None."""
        filename = filename or self.filename
        if filename.is_file():
            with open(filename) as f:
                try:
                    self.update(yaml.safe_load(f))
                except Exception:
                    pass


conf = Config()
conf.reload_all()
