"""Shared data contract (blueprint section 4).

Every engine (intake, geometry, FEA, materials, ranking, prediction) takes and
returns these Pydantic models, so they are the one place where field names and
units are decided. Keep them stable: other modules import them directly.

Units
-----
* Forces are in newtons, pressures and moduli in pascals, temperatures in C.
* Geometry that the user picks on the model (region points, box corners,
  directions) is in the CAD file's OWN coordinates and units, exactly as the
  viewer reports it. ``AnalysisRequest.units`` says what those units are and
  ``length_scale_to_m(units)`` converts them to metres. Engines that work in SI
  (FEA) scale the mesh and the region geometry by that factor.
* Every number shown to a user should be a ``Value``: it carries its unit, an
  optional interval, and where it came from.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONTRACT_VERSION = "1.0"


class Contract(BaseModel):
    """Base class: unknown fields are rejected so typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- values and provenance
ProvenanceKind = Literal["measured", "datasheet", "literature", "fea", "ml_prediction", "rule", "assumption", "user"]


class Provenance(Contract):
    kind: ProvenanceKind
    source_id: str | None = None   # row in the sources table, when there is one
    note: str | None = None


class Value(Contract):
    """Every number the user sees."""

    value: float
    unit: str                      # SI internally: Pa, m, N, kg, s; "mm" etc. only for display values
    low: float | None = None       # uncertainty interval, if known
    high: float | None = None
    provenance: Provenance

    @model_validator(mode="after")
    def _interval_brackets_value(self) -> "Value":
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("low must not be greater than high")
        return self


def rule_value(value: float, unit: str, note: str | None = None) -> Value:
    """A number computed by a deterministic rule (geometry checks and the like)."""
    return Value(value=float(value), unit=unit, provenance=Provenance(kind="rule", note=note))


# ---------------------------------------------------------------- the three dimensions (section 3)
class Mode(str, Enum):
    manufacture = "manufacture"
    simulation_only = "simulation_only"
    material_comparison = "material_comparison"
    process_comparison = "process_comparison"
    design_optimization = "design_optimization"


class ApplicationCategory(str, Enum):
    bracket = "bracket"
    structural_support = "structural_support"
    enclosure = "enclosure"
    connector = "connector"
    mechanism_part = "mechanism_part"
    prototype = "prototype"
    consumer_product = "consumer_product"
    other = "other"


class ProcessId(str, Enum):
    fdm = "fdm"
    sla = "sla"                    # SLA/DLP
    sls = "sls"
    mjf = "mjf"
    injection_molding = "injection_molding"
    cnc_milling = "cnc_milling"
    cnc_turning = "cnc_turning"
    sheet_metal = "sheet_metal"
    casting = "casting"


class Application(Contract):
    category: ApplicationCategory
    description: str | None = Field(default=None, max_length=2000)


# Units the CAD file may be in. STL carries none, so the user is asked.
LengthUnit = Literal["mm", "in", "m"]
_UNIT_TO_M = {"mm": 1e-3, "in": 0.0254, "m": 1.0}


def length_scale_to_m(units: LengthUnit) -> float:
    """Multiply file coordinates by this to get metres."""
    return _UNIT_TO_M[units]


def length_scale_to_mm(units: LengthUnit) -> float:
    """Multiply file coordinates by this to get millimetres (used for display and rules)."""
    return _UNIT_TO_M[units] * 1e3


# ---------------------------------------------------------------- geometry primitives
class Vec3(Contract):
    x: float
    y: float
    z: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def norm(self) -> float:
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)

    def unit(self) -> "Vec3":
        n = self.norm()
        if n == 0:
            raise ValueError("direction must not be the zero vector")
        return Vec3(x=self.x / n, y=self.y / n, z=self.z / n)


def _nonzero(v: Vec3) -> Vec3:
    if v.norm() == 0:
        raise ValueError("direction must not be the zero vector")
    return v


# ---------------------------------------------------------------- regions (where a load or support acts)
# All coordinates are in the CAD file's own units (see module docstring).
class FaceRegion(Contract):
    """Triangles of the uploaded STL, by index into its face list (what a click-select produces)."""

    kind: Literal["faces"] = "faces"
    face_ids: list[int] = Field(min_length=1, max_length=2_000_000)

    @field_validator("face_ids")
    @classmethod
    def _non_negative(cls, v: list[int]) -> list[int]:
        if min(v) < 0:
            raise ValueError("face ids must be >= 0")
        return v


class PatchRegion(Contract):
    """Surface around a picked point: triangles that come within ``radius`` of ``point`` whose
    normals are within ``normal_tolerance_deg`` of ``normal``. Survives remeshing."""

    kind: Literal["patch"] = "patch"
    point: Vec3
    normal: Vec3
    radius: float = Field(gt=0)
    normal_tolerance_deg: float = Field(default=30.0, gt=0, le=180)

    @field_validator("normal")
    @classmethod
    def _normal_nonzero(cls, v: Vec3) -> Vec3:
        return _nonzero(v).unit()


class BoxRegion(Contract):
    """Every boundary triangle whose centroid lies inside an axis-aligned box (scripted cases)."""

    kind: Literal["box"] = "box"
    min: Vec3
    max: Vec3

    @model_validator(mode="after")
    def _ordered(self) -> "BoxRegion":
        if self.min.x > self.max.x or self.min.y > self.max.y or self.min.z > self.max.z:
            raise ValueError("box min must be <= max on every axis")
        return self


class PlaneRegion(Contract):
    """Boundary triangles whose centroids are within ``tolerance`` of a plane, optionally
    only those facing along ``normal`` (scripted cases, e.g. 'the face at x = 0')."""

    kind: Literal["plane"] = "plane"
    point: Vec3
    normal: Vec3
    tolerance: float = Field(gt=0)
    same_facing_only: bool = True

    @field_validator("normal")
    @classmethod
    def _normal_nonzero(cls, v: Vec3) -> Vec3:
        return _nonzero(v).unit()


Region = Annotated[Union[FaceRegion, PatchRegion, BoxRegion, PlaneRegion], Field(discriminator="kind")]


# ---------------------------------------------------------------- loads and supports
class LoadNature(str, Enum):
    """Question 6: how is it loaded?"""

    static = "static"              # steady
    cyclic = "cyclic"              # repeated
    impact = "impact"
    vibration = "vibration"
    unknown = "unknown"


class Load(Contract):
    """A force (N, total over the region) or a pressure (Pa) on a region.

    ``direction`` is the direction the load pushes or pulls in, in file axes; it is
    normalised on validation. For pressure, omit ``direction`` to mean 'normal into
    the surface'.
    """

    id: str = Field(default="load-1", min_length=1, max_length=40)
    region: Region
    kind: Literal["force", "pressure"] = "force"
    magnitude: float = Field(gt=0)               # N for force, Pa for pressure
    direction: Vec3 | None = None
    nature: LoadNature = LoadNature.static
    provenance: Provenance = Field(default_factory=lambda: Provenance(kind="user"))
    label: str | None = Field(default=None, max_length=120)   # e.g. "a 2 kg shelf" for presets

    @model_validator(mode="after")
    def _direction(self) -> "Load":
        if self.direction is not None:
            self.direction = self.direction.unit()
        elif self.kind == "force":
            raise ValueError("a force needs a direction")
        return self

    def force_vector_n(self) -> tuple[float, float, float]:
        """Total force vector in N (force loads only)."""
        if self.kind != "force" or self.direction is None:
            raise ValueError("force_vector_n is only defined for force loads")
        d = self.direction
        return (d.x * self.magnitude, d.y * self.magnitude, d.z * self.magnitude)


class Support(Contract):
    """Where the part is held.

    fixed  : no translation, no rotation (bolted flat / glued)
    pinned : no translation (a pin or bolt it can rotate about)
    roller : no translation along the surface normal only (resting on something)
    ``fixed_axes`` optionally restricts which global axes are held (e.g. ["z"]).
    """

    id: str = Field(default="support-1", min_length=1, max_length=40)
    region: Region
    kind: Literal["fixed", "pinned", "roller"] = "fixed"
    fixed_axes: list[Literal["x", "y", "z"]] | None = None
    label: str | None = Field(default=None, max_length=120)


# ---------------------------------------------------------------- environment and priorities
class Environment(Contract):
    """Question 7: where will it be used?  ``None`` means 'don't know'."""

    indoor: bool | None = True
    outdoor_uv: bool = False
    max_temperature_c: float | None = Field(default=None, ge=-100, le=1500)
    wet: bool = False
    chemicals: str | None = Field(default=None, max_length=200)
    known: bool = True             # False when the user answered "don't know"


class Priority(str, Enum):
    strength = "strength"
    weight = "weight"
    cost = "cost"
    impact = "impact"
    heat = "heat"
    accuracy = "accuracy"
    speed = "speed"
    sustainability = "sustainability"


DEFAULT_PRIORITIES: list[Priority] = list(Priority)


# ---------------------------------------------------------------- material
class MaterialFamily(str, Enum):
    pla = "PLA"
    petg = "PETG"
    abs = "ABS"
    asa = "ASA"
    pc = "PC"
    tpu = "TPU"
    nylon = "PA"
    pla_cf = "PLA-CF"
    petg_cf = "PETG-CF"
    pa_cf = "PA-CF"
    resin_standard = "resin_standard"
    resin_tough = "resin_tough"
    aluminium_6061 = "Al6061"
    steel_mild = "steel_mild"
    stainless_304 = "SS304"
    pp = "PP"
    other = "other"


class MaterialChoice(Contract):
    """Question 2: a specific grade, a family, or no preference."""

    kind: Literal["grade", "family", "none"] = "none"
    grade_id: str | None = Field(default=None, max_length=80)   # row in material_grade, e.g. "bambu-pla-basic"
    family: MaterialFamily | None = None
    brand_note: str | None = Field(default=None, max_length=120)  # "Bambu PLA Basic, white"

    @model_validator(mode="after")
    def _consistent(self) -> "MaterialChoice":
        if self.kind == "grade" and not self.grade_id:
            raise ValueError("kind 'grade' needs grade_id")
        if self.kind == "family" and self.family is None:
            raise ValueError("kind 'family' needs family")
        return self


class MaterialModel(Contract):
    """Properties the FEA engine solves with. Isotropic unless the transversely
    isotropic fields are given (FDM: weaker across layers along ``build_direction``)."""

    name: str
    youngs_modulus: Value          # Pa, in-plane for FDM
    poissons_ratio: Value          # unit "1"
    tensile_strength: Value        # Pa, in-plane for FDM
    density: Value | None = None   # kg/m^3
    # transversely isotropic extension (all optional)
    youngs_modulus_across: Value | None = None    # Pa, along build_direction
    shear_modulus_across: Value | None = None     # Pa
    poissons_ratio_across: Value | None = None
    tensile_strength_across: Value | None = None  # Pa, layer adhesion
    build_direction: Vec3 | None = None
    confidence: Literal["validated", "simulated", "estimated", "insufficient_data"] = "estimated"

    @property
    def is_transversely_isotropic(self) -> bool:
        return self.youngs_modulus_across is not None and self.build_direction is not None


# ---------------------------------------------------------------- process follow-ups (section 5)
class FdmParams(Contract):
    printer: str = Field(default="bambu_p1s", max_length=60)   # key into PRINTERS, or "other"
    nozzle_mm: float = Field(default=0.4, gt=0.05, le=2.0)
    layer_height_mm: float = Field(default=0.2, gt=0.02, le=1.0)
    walls: int = Field(default=2, ge=1, le=20)
    infill_percent: float = Field(default=15, ge=0, le=100)
    infill_pattern: str = Field(default="grid", max_length=30)
    orientation_can_change: bool = True
    build_direction: Vec3 = Field(default_factory=lambda: Vec3(x=0, y=0, z=1))  # file axes

    @field_validator("build_direction")
    @classmethod
    def _dir_unit(cls, v: Vec3) -> Vec3:
        return _nonzero(v).unit()


class MoldingParams(Contract):
    quantity: int = Field(ge=1)
    tooling_budget_usd: float | None = Field(default=None, ge=0)
    surface_finish: str | None = Field(default=None, max_length=60)
    pull_direction: Vec3 = Field(default_factory=lambda: Vec3(x=0, y=0, z=1))

    @field_validator("pull_direction")
    @classmethod
    def _dir_unit(cls, v: Vec3) -> Vec3:
        return _nonzero(v).unit()


class CncParams(Contract):
    quantity: int = Field(ge=1)
    tightest_tolerance_mm: float | None = Field(default=None, gt=0)
    axes: Literal[3, 5] = 3
    min_tool_radius_mm: float = Field(default=1.5, gt=0)


class SheetMetalParams(Contract):
    thickness_mm: float | None = Field(default=None, gt=0)
    bend_method: str | None = Field(default=None, max_length=60)


class SlaParams(Contract):
    resin: str | None = Field(default=None, max_length=60)
    post_cure: bool | None = None


class ProcessParams(Contract):
    """Only the block for the chosen process is filled in."""

    fdm: FdmParams | None = None
    sla: SlaParams | None = None
    molding: MoldingParams | None = None
    cnc: CncParams | None = None
    sheet_metal: SheetMetalParams | None = None
    quantity: int | None = Field(default=None, ge=1)


# ---------------------------------------------------------------- the request (section 4)
Workflow = Literal["A", "B", "C", "D", "E"]


class Gap(Contract):
    """Something the user didn't know, and what that withholds (section 5, 'missing')."""

    field: str
    still_works: list[str]
    withheld: list[str]


class AnalysisRequest(Contract):
    contract_version: str = CONTRACT_VERSION
    cad_file_id: str = Field(min_length=1, max_length=80)
    mode: Mode
    application: Application
    process_id: ProcessId | None = None           # None = not sure
    material: MaterialChoice = Field(default_factory=MaterialChoice)
    loads: list[Load] = Field(default_factory=list, max_length=20)
    supports: list[Support] = Field(default_factory=list, max_length=20)
    environment: Environment = Field(default_factory=Environment)
    priorities: list[Priority] = Field(default_factory=lambda: list(DEFAULT_PRIORITIES))
    units: LengthUnit = "mm"
    units_confirmed: bool = True                  # False if the user said "not sure" (default mm assumed)
    load_nature: LoadNature = LoadNature.static   # question 6, applies to all loads unless a load overrides it
    process_params: ProcessParams = Field(default_factory=ProcessParams)
    max_deflection_mm: float | None = Field(default=None, gt=0)

    @property
    def material_grade_id(self) -> str | None:
        return self.material.grade_id if self.material.kind == "grade" else None

    @field_validator("priorities")
    @classmethod
    def _priorities_unique(cls, v: list[Priority]) -> list[Priority]:
        if len(set(v)) != len(v):
            raise ValueError("priorities must not repeat")
        # anything the user didn't rank goes to the end in default order
        return v + [p for p in DEFAULT_PRIORITIES if p not in v]

    @model_validator(mode="after")
    def _checks(self) -> "AnalysisRequest":
        ids = [x.id for x in self.loads] + [x.id for x in self.supports]
        if len(set(ids)) != len(ids):
            raise ValueError("load and support ids must be unique")
        if self.mode == Mode.simulation_only and self.material.kind == "none":
            raise ValueError("simulation only needs a material (grade or family)")
        if self.process_id == ProcessId.fdm and self.process_params.fdm is None:
            self.process_params.fdm = FdmParams()
        if self.process_id == ProcessId.injection_molding and self.process_params.molding is None:
            raise ValueError("injection molding needs a quantity")
        if self.process_id in (ProcessId.cnc_milling, ProcessId.cnc_turning) and self.process_params.cnc is None:
            raise ValueError("CNC needs a quantity")
        return self

    # -------------------------------------------------- helpers
    def length_scale_to_m(self) -> float:
        return length_scale_to_m(self.units)

    def workflow(self) -> Workflow:
        """Section 3 decision logic."""
        if self.mode == Mode.simulation_only:
            return "E"
        has_process = self.process_id is not None
        has_material = self.material.kind != "none"
        if has_process and has_material:
            return "C"
        if has_process:
            return "A"
        if has_material:
            return "B"
        return "D"

    def gaps(self) -> list[Gap]:
        """Section 5 'When information is missing'."""
        out: list[Gap] = []
        if not self.loads or not self.supports:
            out.append(Gap(
                field="loads_and_supports",
                still_works=["geometry checks", "manufacturability", "material shortlist"],
                withheld=["stress", "safety factor", "failure location"],
            ))
        if not self.environment.known or self.environment.max_temperature_c is None:
            out.append(Gap(
                field="operating_temperature",
                still_works=["everything, with room temperature (23 C) assumed and labeled"],
                withheld=[],
            ))
        if not self.units_confirmed:
            out.append(Gap(
                field="units",
                still_works=[],
                withheld=["all sizes and stresses until the units are confirmed"],
            ))
        natures = {self.load_nature} | {l.nature for l in self.loads}
        if LoadNature.unknown in natures:
            out.append(Gap(
                field="load_nature",
                still_works=["static analysis"],
                withheld=["any claim about service life"],
            ))
        return out

    def can_run_fea(self) -> bool:
        return bool(self.loads and self.supports and self.units_confirmed and self.material.kind != "none")


# ---------------------------------------------------------------- geometry output (section 7)
Severity = Literal["info", "warning", "problem"]
Reliability = Literal["exact", "good", "approximate", "heuristic"]


class Finding(Contract):
    check: str                                     # machine id, e.g. "fdm.min_wall"
    severity: Severity
    title: str                                     # one line for the user
    detail: str                                    # what it means and what to do
    locations: list[Vec3] = Field(default_factory=list)   # file coordinates, for viewer markers
    measured: Value | None = None
    limit: Value | None = None
    process_id: ProcessId | None = None            # None = applies to every process
    reliability: Reliability = "good"


class GeometryReport(Contract):
    cad_file_id: str
    units: LengthUnit
    triangles: int
    watertight: bool
    winding_consistent: bool
    bodies: int
    extents_mm: Vec3
    bounding_box_min_mm: Vec3
    surface_area_mm2: float
    volume_mm3: float | None = None
    center_of_mass_mm: Vec3 | None = None
    min_wall_mm: float | None = None
    median_wall_mm: float | None = None
    min_section_area_mm2: float | None = None
    findings: list[Finding] = Field(default_factory=list)
    features: dict[str, float] = Field(default_factory=dict)  # engineered numbers for ML (section 7)
    checks_run: list[str] = Field(default_factory=list)
    checks_skipped: dict[str, str] = Field(default_factory=dict)  # check -> reason
    elapsed_s: float = 0.0


# ---------------------------------------------------------------- ranking output (used later)
class Candidate(Contract):
    process_id: str
    material_grade_id: str
    compatibility: Literal["compatible", "needs_equipment", "not_recommended", "unknown"]
    hard_constraint_failures: list[str] = Field(default_factory=list)
    scores: dict[str, Value] = Field(default_factory=dict)   # per criterion, not one opaque total
    safety_factor: Value | None = None
    confidence: Literal["validated", "simulated", "estimated", "insufficient_data"]
    reasons: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- intake questions (for process modules)
class Question(Contract):
    id: str
    text: str
    answer_type: Literal["choice", "number", "text", "bool", "vector", "ranking", "faces"]
    choices: list[str] | None = None
    unit: str | None = None
    required: bool = False
    default: object | None = None
