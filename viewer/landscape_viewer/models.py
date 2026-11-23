"""User controls. Validation happens before any rendering is queued."""
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import Annotated, Literal
from .labels import validate_label


class DisplayOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(default="", max_length=200)
    label: str = Field(default="", max_length=200)

    @field_validator("name", "label")
    @classmethod
    def display_text(cls, value):
        return validate_label(value)


class FeatureOptions(DisplayOptions):
    geometry: bool = True
    labels: Literal["inherit", "show", "hide"] = "inherit"
    show_name: bool | None = None
    uncertainty: bool = True
    level50: bool = True
    levelouter: bool = True
    shade: bool = True
    color: str = ""
    contour_color: str | None = None  # None inherits the view; empty matches the feature.
    offset: tuple[float, float] = (15, 18)
    probabilities: list[Literal["P_morph", "P_loc", "P_reg"]] | None = None
    strength: Literal["off", "median", "interval"] | None = None
    position: Literal["off", "median", "interval"] | None = None

    @field_validator("labels", mode="before")
    @classmethod
    def legacy_label_visibility(cls, value):
        # Older views stored True even when only a colour/name was edited.
        # Preserve explicit hiding; otherwise follow the new class choice.
        if isinstance(value, bool):
            return "inherit" if value else "hide"
        return value

    @field_validator("color", "contour_color")
    @classmethod
    def color_hex(cls, value):
        import re
        if value and not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            raise ValueError("Use a six-digit hexadecimal colour.")
        return value


class ClassLabelOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    labels: bool = True
    show_name: bool = True
    position: Literal["off", "median", "interval"] = "off"
    probabilities: list[Literal["P_morph", "P_loc", "P_reg"]] = Field(default_factory=list)
    strength: Literal["off", "median", "interval"] = "off"


PaperKey = Annotated[str, Field(min_length=1, max_length=300)]
PaperOffset = Annotated[float, Field(ge=-500, le=500, allow_inf_nan=False)]
MassLimit = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class PaperOptions(BaseModel):
    """Settings specific to the flat figure; the ordinary feature selection and names are shared."""
    model_config = ConfigDict(extra="forbid")
    m1: bool = True
    m2: bool = True
    m1_limits: tuple[MassLimit, MassLimit] | None = None
    m2_limits: tuple[MassLimit, MassLimit] | None = None
    density_hpd: bool = True
    posterior_geometry: bool = True
    reference_geometry: bool = False
    marginal_band: bool = True
    markers: bool = True
    marker_intervals: bool = True
    projections: bool = False
    projection_band: bool = False
    extents: bool = False
    metrics: bool = False
    metric_intervals: bool = False
    # None means the automatic choice; [] is an explicit empty selection.
    pairs: list[PaperKey] | None = Field(None, max_length=5000)
    families: list[PaperKey] | None = Field(None, max_length=1000)
    projection_features: list[PaperKey] | None = Field(None, max_length=500)
    family_labels: dict[PaperKey, Annotated[str, Field(max_length=200)]] = Field(default_factory=dict, max_length=1000)
    offsets: dict[PaperKey, tuple[PaperOffset, PaperOffset]] = Field(default_factory=dict, max_length=1500)

    @field_validator("m1_limits", "m2_limits")
    @classmethod
    def ordered_mass_limits(cls, value):
        if value is not None and value[0] >= value[1]:
            raise ValueError("Mass limits must be positive and strictly increasing.")
        return value

    @field_validator("family_labels")
    @classmethod
    def display_labels(cls, value):
        return {key:validate_label(label) for key,label in value.items()}


class View(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected: list[str] = Field(default_factory=list, max_length=500)
    parameter_panel: bool = False
    parameters: list[str] = Field(default_factory=list, max_length=4)
    parameter_options: dict[str, DisplayOptions] = Field(default_factory=dict)
    features: dict[str, FeatureOptions] = Field(default_factory=dict)
    class_labels: dict[str, ClassLabelOptions] = Field(default_factory=dict)
    paper: PaperOptions = Field(default_factory=PaperOptions)
    elevation: float = Field(32, ge=5, le=85)
    azimuth: float = Field(-62, ge=-180, le=180)
    zoom: float = Field(1.30, ge=.6, le=1.8)
    height: float = Field(.62, ge=.1, le=1.5)
    density_floor: float = Field(1e-4, gt=0)
    light_azimuth: float = Field(135, ge=0, le=360)
    light_altitude: float = Field(55, ge=0, le=90)
    cmap: Literal["magma", "inferno", "viridis", "plasma", "cividis"] = "magma"
    geometry: bool = True
    labels: bool = True
    show_name: bool = True
    uncertainty: bool = True
    level50: bool = True
    levelouter: bool = True
    valley_shading: bool = True
    other_shading: bool = False
    legend: bool = True
    axes: bool = True
    caption: bool = True
    title: str = Field("POSTERIOR MASS LANDSCAPE", max_length=160)
    label_size: float = Field(13, ge=7, le=26)
    line_width: float = Field(1.25, ge=.25, le=4)
    contour_color: str = Field("", pattern=r"^(#[0-9a-fA-F]{6})?$")
    probabilities: list[Literal["P_morph", "P_loc", "P_reg"]] = Field(default_factory=list)
    strength: Literal["off", "median", "interval"] = "off"
    position: Literal["off", "median", "interval"] = "off"
    width: Literal[640, 1280, 1600, 1920, 2560, 3840] = 1920
    export_name: str = Field("landscape",min_length=1,max_length=80,pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class Movie(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intro: float = Field(4, ge=0, le=120)
    oscillation: float = Field(22, gt=0, le=600)
    outro: float = Field(4, ge=0, le=120)
    speed: float = Field(1, ge=.1, le=10)
    draws: int = Field(20, ge=1, le=2000)
    seed: int = Field(1729, ge=0, le=2**32-1)
    indices: list[int] | None = Field(None, max_length=2000)
    smoothness: float = Field(1, ge=0, le=1)
    interpolation: Literal["cosine", "linear"] = "cosine"
    width: Literal[640, 1280, 1920, 2560, 3840] = 1920
    fps: Literal[8, 12, 24, 25, 30, 60] = 30
    quality: int = Field(20, ge=0, le=40)
    preset: Literal["ultrafast", "fast", "medium", "slow"] = "medium"
    status: bool = True
    information: bool = False
    extra_web_width: Literal[640, 1280, 1920] | None = None
    density_ceiling: float | None = Field(None, gt=0)


class DatasetNames(BaseModel):
    model_config = ConfigDict(extra="forbid")
    density: str = "p"
    m1: str = "m1"
    m2: str = "m2"
    mask: str = "mask"
    weights: str = "weights"
    chain: str = "chain_id"
    parameter: str = ""


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["prepare", "preview", "figure", "paper_preview", "paper", "movie_preview", "movie", "bundle", "table"]
    view: View = Field(default_factory=View)
    movie: Movie = Field(default_factory=Movie)
    datasets: DatasetNames = Field(default_factory=DatasetNames)
    table_all: bool = False
    table_1d: bool = False
    table_probabilities: bool = False
    table_intervals: bool = False
    bundle_include_draws: bool = True


def engine_settings(view):
    mapping = {
        "elevation":"SURFACE_ELEVATION", "azimuth":"SURFACE_AZIMUTH", "zoom":"SURFACE_ZOOM",
        "height":"SURFACE_HEIGHT", "density_floor":"SURFACE_DENSITY_FLOOR",
        "light_azimuth":"SURFACE_LIGHT_AZIMUTH", "light_altitude":"SURFACE_LIGHT_ALTITUDE",
        "cmap":"SURFACE_CMAP", "geometry":"SHOW_GEOMETRY", "labels":"SHOW_FEATURE_LABELS",
        "uncertainty":"SHOW_UNCERTAINTY", "level50":"SHOW_LEVEL50", "levelouter":"SHOW_LEVELOUTER",
        "valley_shading":"SHOW_VALLEY_SHADING", "other_shading":"SHADE_OTHER_REGIONS",
        "legend":"SHOW_FEATURE_KEY", "axes":"SURFACE_SHOW_LABELS", "caption":"SURFACE_SHOW_CAPTION",
        "title":"SURFACE_TITLE", "label_size":"FEATURE_LABEL_SIZE", "line_width":"FEATURE_LINE_WIDTH",
        "probabilities":"LABEL_PROBABILITIES", "strength":"LABEL_STRENGTH",
        "show_name":"LABEL_SHOW_NAME", "class_labels":"CLASS_LABEL_OPTIONS",
        "position":"LABEL_POSITION",
        "contour_color":"CONTOUR_COLOR"}
    settings = {dst:view[src] for src,dst in mapping.items()}
    settings["FEATURE_OPTIONS"] = {
        key:{k:v for k,v in options.items() if v is not None}
        for key,options in view["features"].items()}
    return settings
