"""Steady counterflow heat recovery from a condenser to parallel air coils."""

from bisect import bisect_left
from dataclasses import dataclass
from math import isclose, isfinite, log1p, sqrt
from typing import Iterable, Protocol, Sequence


@dataclass(frozen=True)
class HotPoint:
    """Cumulative released heat measured from the compressor discharge."""

    q_kw: float
    t_c: float
    label: str = ""


@dataclass(frozen=True)
class AirUnit:
    name: str
    inlet_c: float
    target_c: float
    flow_m3h: float
    min_approach_k: float = 5.0
    rho_kg_m3: float = 1.2
    cp_kj_kgk: float = 1.005

    def __post_init__(self):
        _require_finite(
            self.inlet_c, self.target_c, self.flow_m3h,
            self.min_approach_k, self.rho_kg_m3, self.cp_kj_kgk,
        )
        if self.flow_m3h < 0:
            raise ValueError(f"{self.name} — расход воздуха должен быть неотрицательным.")
        if min(self.min_approach_k, self.rho_kg_m3, self.cp_kj_kgk) <= 0:
            raise ValueError(f"{self.name} — напор, плотность и теплоёмкость должны быть положительными.")
        _require_finite(self.capacity_kw_k, self.demand_kw)

    @property
    def capacity_kw_k(self) -> float:
        return self.flow_m3h * self.rho_kg_m3 * self.cp_kj_kgk / 3600.0

    @property
    def demand_kw(self) -> float:
        return self.capacity_kw_k * max(self.target_c - self.inlet_c, 0.0)


@dataclass(frozen=True)
class Coolant:
    """Constant liquid properties used throughout the intermediate loop."""

    name: str
    cp_kj_kgk: float
    rho_kg_m3: float
    reference_c: float | None = None
    concentration_pct: float | None = None
    kind: str | None = None

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("Укажите название теплоносителя.")
        _require_finite(self.cp_kj_kgk, self.rho_kg_m3)
        if min(self.cp_kj_kgk, self.rho_kg_m3) <= 0:
            raise ValueError("Плотность и теплоёмкость теплоносителя должны быть положительными.")
        if self.reference_c is not None:
            _require_finite(self.reference_c)
        if self.concentration_pct is not None:
            _require_finite(self.concentration_pct)
            if not 0 <= self.concentration_pct <= 100:
                raise ValueError("Массовая концентрация должна быть от 0 до 100%.")


@dataclass(frozen=True)
class ExchangePoint:
    q_kw: float
    hot_c: float
    water_c: float
    label: str

    @property
    def gap_k(self) -> float:
        return self.hot_c - self.water_c


@dataclass(frozen=True)
class CoilResult:
    name: str
    duty_kw: float
    demand_kw: float
    backup_kw: float
    inlet_c: float
    outlet_c: float
    target_c: float
    flow_m3h: float
    min_gap_k: float | None
    ua_kw_k: float
    mass_flow_kg_s: float = 0.0


@dataclass(frozen=True)
class RecoveryResult:
    recovered_kw: float
    demand_kw: float
    backup_kw: float
    reject_kw: float
    supply_c: float | None
    return_c: float | None
    flow_m3h: float
    recovery_min_gap_k: float | None
    recovery_limit_label: str | None
    recovery_limit_q_kw: float | None
    coil_min_gap_k: float | None
    coil_limit_name: str | None
    ua_recovery_kw_k: float
    ua_total_kw_k: float
    coils: tuple[CoilResult, ...]
    supply_min_c: float | None
    supply_max_c: float | None
    recovery_profile: tuple[ExchangePoint, ...]
    mass_flow_kg_s: float = 0.0


class CondenserZone(Protocol):
    name: str
    t_in_c: float
    t_out_c: float
    duty_kw: float


def _require_finite(*values: float) -> None:
    if not all(isfinite(value) for value in values):
        raise ValueError("Исходные данные должны быть конечными числами.")


WATER = Coolant("Вода", 4.187, 995.0)


def glycol_coolant(kind: str, concentration_pct: float, reference_c: float) -> Coolant:
    """Evaluate aqueous glycol properties at the specified temperature and 1 bar."""
    names = {"MEG": "Этиленгликоль", "MPG": "Пропиленгликоль"}
    kind = kind.strip().upper()
    if kind not in names:
        raise ValueError("Для раствора гликоля укажите MEG (этиленгликоль) или MPG (пропиленгликоль).")
    _require_finite(concentration_pct, reference_c)
    if not 0 <= concentration_pct <= 60:
        raise ValueError("Модель CoolProp для этого гликоля применима от 0 до 60% по массе.")

    try:
        from CoolProp.CoolProp import PropsSI
    except ImportError as error:
        raise RuntimeError("CoolProp не установлен. Установите зависимости программы.") from error

    fluid = f"INCOMP::{kind}[{concentration_pct / 100}]"
    state = ("T", reference_c + 273.15, "P", 100_000.0, fluid)
    try:
        cp_kj_kgk = PropsSI("Cpmass", *state) / 1000.0
        rho_kg_m3 = PropsSI("Dmass", *state)
    except ValueError as error:
        raise ValueError(
            "CoolProp не определяет свойства жидкого раствора при заданных температуре и концентрации."
        ) from error
    return Coolant(
        f"{names[kind]} {concentration_pct:g}%",
        cp_kj_kgk, rho_kg_m3, reference_c, concentration_pct, kind,
    )


def _resolve_coolant(
    medium: Coolant, legacy_cp: float | None, legacy_rho: float | None,
) -> Coolant:
    if legacy_cp is None and legacy_rho is None:
        return medium
    if medium is not WATER:
        raise ValueError("Передайте теплоноситель либо отдельные значения теплоёмкости и плотности.")
    cp = WATER.cp_kj_kgk if legacy_cp is None else legacy_cp
    rho = WATER.rho_kg_m3 if legacy_rho is None else legacy_rho
    return Coolant(WATER.name, cp, rho)


def profile_from_zones(zones: Iterable[CondenserZone]) -> tuple[HotPoint, ...]:
    """Construct a continuous condenser profile from nonzero heat-rejection zones."""
    zones = tuple(zones)
    if not zones:
        raise ValueError("Требуется хотя бы одна расчётная зона конденсатора.")
    for zone in zones:
        _require_finite(zone.t_in_c, zone.t_out_c, zone.duty_kw)
        if zone.duty_kw < 0:
            raise ValueError("Мощность зоны конденсатора должна быть неотрицательной.")

    active = tuple(zone for zone in zones if zone.duty_kw > 0)
    if not active:
        return (HotPoint(0.0, zones[0].t_in_c, "На выходе из компрессора"),)

    points = [HotPoint(0.0, active[0].t_in_c, "На выходе из компрессора")]
    for index, zone in enumerate(active):
        previous = points[-1]
        if not isclose(zone.t_in_c, previous.t_c, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("Температуры на границе зон конденсатора должны совпадать.")
        if index + 1 < len(active):
            next_name = active[index + 1].name
            label = f"На участке «{zone.name}»" if next_name == zone.name else f"«{zone.name}» → «{next_name}»"
        else:
            label = f"После участка «{zone.name}»"
        points.append(HotPoint(previous.q_kw + zone.duty_kw, zone.t_out_c, label))
    _validate_profile(points)
    return tuple(points)


def _validate_profile(profile: Sequence[HotPoint]) -> None:
    if not profile or profile[0].q_kw != 0:
        raise ValueError("Горячий профиль должен начинаться с нулевой отобранной мощности.")
    for point in profile:
        _require_finite(point.q_kw, point.t_c)
    for left, right in zip(profile, profile[1:]):
        if right.q_kw <= left.q_kw or right.t_c > left.t_c:
            raise ValueError("Тепловая координата должна возрастать, а температура — не возрастать.")


def _validate_settings(water_delta_k: float, min_approach_k: float) -> None:
    _require_finite(water_delta_k, min_approach_k)
    if min(water_delta_k, min_approach_k) <= 0:
        raise ValueError("Перепад температур теплоносителя и минимальный напор должны быть положительными.")


def _active_units(units: Sequence[AirUnit]) -> tuple[AirUnit, ...]:
    return tuple(unit for unit in units if unit.demand_kw > 0)


def _used_hot_profile(profile: Sequence[HotPoint], duty_kw: float) -> tuple[HotPoint, ...]:
    if duty_kw == 0:
        return (profile[0],)
    end = bisect_left([point.q_kw for point in profile], duty_kw)
    if profile[end].q_kw == duty_kw:
        return tuple(profile[:end + 1])
    left, right = profile[end - 1], profile[end]
    fraction = (duty_kw - left.q_kw) / (right.q_kw - left.q_kw)
    temperature = left.t_c + fraction * (right.t_c - left.t_c)
    return (*profile[:end], HotPoint(duty_kw, temperature, "На выходе из утилизатора"))


def _bounds(
    profile: Sequence[HotPoint],
    active: Sequence[AirUnit],
    fraction: float,
    duty_kw: float,
    water_delta_k: float,
    min_approach_k: float,
) -> tuple[float, float]:
    lower = max(
        max(
            unit.inlet_c + fraction * (unit.target_c - unit.inlet_c),
            unit.inlet_c + water_delta_k,
        ) + unit.min_approach_k
        for unit in active
    )
    if duty_kw == 0:
        return lower, profile[0].t_c - min_approach_k
    upper = min(
        point.t_c + water_delta_k * (point.q_kw / duty_kw) - min_approach_k
        for point in _used_hot_profile(profile, duty_kw)
    )
    return lower, upper


def supply_bounds(
    profile: Sequence[HotPoint],
    units: Sequence[AirUnit],
    duty_kw: float,
    water_delta_k: float,
    min_approach_k: float = 5.0,
) -> tuple[float, float]:
    """Bounds at fixed common load fraction, using a right-hand limit at zero duty."""
    _validate_profile(profile)
    _validate_settings(water_delta_k, min_approach_k)
    _require_finite(duty_kw)
    active = _active_units(units)
    demand = sum(unit.demand_kw for unit in active)
    if not active:
        raise ValueError("Требуется хотя бы одна ветвь с положительной тепловой нагрузкой.")
    if duty_kw < 0 or duty_kw > min(demand, profile[-1].q_kw):
        raise ValueError("Мощность за пределами теплового баланса источника и потребителей.")
    return _bounds(profile, active, duty_kw / demand, duty_kw, water_delta_k, min_approach_k)


def _lmtd(first: float, second: float) -> float:
    if min(first, second) <= 0:
        raise ValueError("Для расчёта UA температурные напоры должны быть положительными.")
    high, low = max(first, second), min(first, second)
    difference = high - low
    return low if difference == 0 else difference / log1p(difference / low)


def _exchange_profile(
    points: Sequence[HotPoint], supply_c: float, water_delta_k: float
) -> tuple[ExchangePoint, ...]:
    duty_kw = points[-1].q_kw
    return tuple(
        ExchangePoint(point.q_kw, point.t_c, supply_c - water_delta_k * point.q_kw / duty_kw, point.label)
        for point in points
    )


def _branches(
    units: Sequence[AirUnit], fraction: float, supply_c: float | None,
    return_c: float | None, volume_per_kw: float, mass_per_kw: float,
) -> tuple[CoilResult, ...]:
    results = []
    for unit in units:
        demand = unit.demand_kw
        duty = demand * fraction
        outlet = unit.inlet_c
        gap = None
        ua = 0.0
        if duty > 0 and supply_c is not None and return_c is not None:
            outlet += fraction * (unit.target_c - unit.inlet_c)
            warm_end, cold_end = supply_c - outlet, return_c - unit.inlet_c
            gap = min(warm_end, cold_end)
            ua = duty / _lmtd(warm_end, cold_end)
        results.append(
            CoilResult(unit.name, duty, demand, demand - duty, unit.inlet_c, outlet,
                       unit.target_c, duty * volume_per_kw, gap, ua, duty * mass_per_kw)
        )
    return tuple(results)


def _minimum_temperature_cost(objective, lower: float, upper: float) -> float:
    # Each local gap is affine in the supply temperature. Its reciprocal is convex.
    # A golden-section search therefore suffices, including an optimum at either edge.
    left, right = lower, upper
    ratio = (sqrt(5.0) - 1.0) / 2.0
    x_left = right - ratio * (right - left)
    x_right = left + ratio * (right - left)
    f_left, f_right = objective(x_left), objective(x_right)
    for _ in range(80):
        if right - left <= 1e-8:
            break
        if f_left < f_right:
            right, x_right, f_right = x_right, x_left, f_left
            x_left = right - ratio * (right - left)
            f_left = objective(x_left)
        else:
            left, x_left, f_left = x_left, x_right, f_right
            x_right = left + ratio * (right - left)
            f_right = objective(x_right)
    return min((lower, (left + right) / 2.0, upper), key=objective)


def _result(
    profile: Sequence[HotPoint],
    units: Sequence[AirUnit],
    water_delta_k: float,
    min_approach_k: float,
    supply_c: float | None,
    medium: Coolant,
) -> RecoveryResult:
    _validate_profile(profile)
    _validate_settings(water_delta_k, min_approach_k)
    active = _active_units(units)
    demand = sum(unit.demand_kw for unit in active)
    available = profile[-1].q_kw
    ceiling = min(demand, available)
    mass_per_kw = 1.0 / (medium.cp_kj_kgk * water_delta_k)
    volume_per_kw = 3600.0 * mass_per_kw / medium.rho_kg_m3

    def bounds(duty_kw):
        return _bounds(profile, active, duty_kw / demand, duty_kw, water_delta_k, min_approach_k)

    def feasible(duty_kw):
        lower, upper = bounds(duty_kw)
        if supply_c is None:
            return lower <= upper
        return lower <= supply_c <= upper

    if ceiling == 0 or not feasible(0):
        duty = 0.0
    elif feasible(ceiling):
        duty = ceiling
    else:
        left, right = 0.0, ceiling
        for _ in range(65):
            middle = (left + right) / 2.0
            if feasible(middle):
                left = middle
            else:
                right = middle
        duty = left if left > 1e-12 else 0.0

    return_c = supply_c - water_delta_k if supply_c is not None else None
    if duty == 0:
        return RecoveryResult(
            recovered_kw=0.0, demand_kw=demand, backup_kw=demand, reject_kw=available,
            supply_c=supply_c, return_c=return_c, flow_m3h=0.0,
            recovery_min_gap_k=None, recovery_limit_label=None, recovery_limit_q_kw=None,
            coil_min_gap_k=None, coil_limit_name=None, ua_recovery_kw_k=0.0, ua_total_kw_k=0.0,
            coils=_branches(units, 0.0, supply_c, return_c, volume_per_kw, mass_per_kw),
            supply_min_c=None, supply_max_c=None, recovery_profile=(),
        )

    lower, upper = bounds(duty)
    fraction = duty / demand
    hot_points = _used_hot_profile(profile, duty)

    def evaluate(candidate):
        recovery = _exchange_profile(hot_points, candidate, water_delta_k)
        ua_recovery = sum(
            (right.q_kw - left.q_kw) / _lmtd(left.gap_k, right.gap_k)
            for left, right in zip(recovery, recovery[1:])
        )
        coils = _branches(
            units, fraction, candidate, candidate - water_delta_k, volume_per_kw, mass_per_kw,
        )
        return recovery, ua_recovery, coils, ua_recovery + sum(coil.ua_kw_k for coil in coils)

    if supply_c is None:
        supply_c = _minimum_temperature_cost(lambda t: evaluate(t)[3], lower, upper)
    return_c = supply_c - water_delta_k
    recovery, ua_recovery, coils, ua_total = evaluate(supply_c)
    min_recovery = min(recovery, key=lambda point: point.gap_k)
    min_coil = min((coil for coil in coils if coil.min_gap_k is not None), key=lambda coil: coil.min_gap_k)
    return RecoveryResult(
        recovered_kw=duty, demand_kw=demand, backup_kw=demand - duty, reject_kw=available - duty,
        supply_c=supply_c, return_c=return_c, flow_m3h=duty * volume_per_kw,
        recovery_min_gap_k=min_recovery.gap_k, recovery_limit_label=min_recovery.label,
        recovery_limit_q_kw=min_recovery.q_kw, coil_min_gap_k=min_coil.min_gap_k,
        coil_limit_name=min_coil.name, ua_recovery_kw_k=ua_recovery, ua_total_kw_k=ua_total,
        coils=coils, supply_min_c=lower, supply_max_c=upper, recovery_profile=recovery,
        mass_flow_kg_s=duty * mass_per_kw,
    )


def find_graph(
    profile: Sequence[HotPoint], units: Sequence[AirUnit], water_delta_k: float = 20.0,
    min_approach_k: float = 5.0, *, medium: Coolant = WATER,
    water_cp_kj_kgk: float | None = None, water_rho_kg_m3: float | None = None,
) -> RecoveryResult:
    """Maximise load coverage, then minimise total required conductance."""
    return _result(
        profile, units, water_delta_k, min_approach_k, None,
        _resolve_coolant(medium, water_cp_kj_kgk, water_rho_kg_m3),
    )


def check_graph(
    profile: Sequence[HotPoint], units: Sequence[AirUnit], supply_c: float, return_c: float,
    min_approach_k: float = 5.0, *, medium: Coolant = WATER,
    water_cp_kj_kgk: float | None = None, water_rho_kg_m3: float | None = None,
) -> RecoveryResult:
    """Find the highest deliverable duty at the specified supply and return."""
    _require_finite(supply_c, return_c)
    return _result(
        profile, units, supply_c - return_c, min_approach_k, supply_c,
        _resolve_coolant(medium, water_cp_kj_kgk, water_rho_kg_m3),
    )
