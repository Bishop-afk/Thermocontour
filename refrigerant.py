"""Subcritical refrigeration cycles and an independent R134a pressure check."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache


FLUIDS = {name: name for name in ("R134a", "R22", "R32", "R410A", "R407C", "R507A")}
BLENDS = frozenset(("R410A", "R407C", "R507A"))
_CONDENSATION_INTERVALS = 16

DESCRIPTIONS = {
    "1": "Пар на линии насыщения при давлении кипения",
    "1e": "Выход испарителя",
    "1′": "Всасывание компрессора",
    "2s": "Изоэнтропная точка сжатия",
    "2": "Нагнетание компрессора",
    "2″": "Начало конденсации",
    "3": "Конец конденсации",
    "3′": "Жидкость перед вентилем",
    "4": "После дросселирования",
}


@dataclass(frozen=True)
class CycleInput:
    fluid: str = "R134a"
    cooling_kw: float = 952.0
    evap_c: float = 2.5
    cond_c: float = 51.0
    evap_superheat_k: float = 5.0
    suction_superheat_k: float = 0.0
    subcool_k: float = 5.0
    eta_is: float = 0.90


@dataclass(frozen=True)
class StatePoint:
    label: str
    description: str
    t_c: float
    p_kpa: float
    h_kj_kg: float
    s_kj_kgk: float
    quality: float | None = None
    density_kg_m3: float | None = None


@dataclass(frozen=True)
class CondenserZone:
    name: str
    t_in_c: float
    t_out_c: float
    duty_kw: float


@dataclass(frozen=True)
class Cycle:
    inputs: CycleInput
    source: str
    mass_flow_kg_s: float
    compressor_kw: float
    suction_gain_kw: float
    condenser_kw: float
    cop: float
    balance_error_kw: float
    states: dict[str, StatePoint]
    zones: tuple[CondenserZone, ...]
    thermal_zones: tuple[CondenserZone, ...]


@dataclass(frozen=True)
class PressureCheck:
    label: str
    calc_kpa: float
    reference_kpa: float
    deviation_pct: float


def _assemble_cycle(
    inputs: CycleInput, source: str, states: dict[str, StatePoint],
    condensation_points: tuple[StatePoint, ...] = (),
) -> Cycle:
    evap_out = states.get("1e", states["1′"])
    suction, isentropic, discharge = (states[key] for key in ("1′", "2s", "2"))
    sat_vapor, sat_liquid, liquid, valve = (states[key] for key in ("2″", "3", "3′", "4"))

    specific_cooling = evap_out.h_kj_kg - valve.h_kj_kg
    specific_work = discharge.h_kj_kg - suction.h_kj_kg
    if specific_cooling <= 0 or specific_work <= 0:
        raise ValueError("Удельная холодопроизводительность и работа сжатия должны быть положительными.")
    if discharge.h_kj_kg < sat_vapor.h_kj_kg - 1e-8:
        raise ValueError("В этом режиме на нагнетании двухфазная смесь. Для этой модели требуется сухое нагнетание.")
    if isentropic.h_kj_kg <= suction.h_kj_kg:
        raise ValueError("Рассчитанное изоэнтропное сжатие не повышает энтальпию.")

    mass_flow = inputs.cooling_kw / specific_cooling
    compressor_kw = mass_flow * specific_work
    suction_gain_kw = mass_flow * (suction.h_kj_kg - evap_out.h_kj_kg)
    condenser_kw = mass_flow * (discharge.h_kj_kg - liquid.h_kj_kg)
    zones = (
        CondenserZone("Снятие перегрева", discharge.t_c, sat_vapor.t_c,
                      mass_flow * max(0.0, discharge.h_kj_kg - sat_vapor.h_kj_kg)),
        CondenserZone("Конденсация", sat_vapor.t_c, sat_liquid.t_c,
                      mass_flow * (sat_vapor.h_kj_kg - sat_liquid.h_kj_kg)),
        CondenserZone("Переохлаждение", sat_liquid.t_c, liquid.t_c,
                      mass_flow * max(0.0, sat_liquid.h_kj_kg - liquid.h_kj_kg)),
    )
    thermal_zones = zones
    if condensation_points:
        thermal_zones = _condensation_profile(condensation_points, mass_flow, zones)
    return Cycle(
        inputs, source, mass_flow, compressor_kw, suction_gain_kw, condenser_kw,
        specific_cooling / specific_work,
        condenser_kw - math.fsum((inputs.cooling_kw, compressor_kw, suction_gain_kw)),
        states, zones, thermal_zones,
    )


def _condensation_profile(
    points: tuple[StatePoint, ...], mass_flow: float, zones: tuple[CondenserZone, ...],
) -> tuple[CondenserZone, ...]:
    """Use equilibrium state points at constant pressure and interpolate between them."""
    segments = [zones[0]]
    previous_temp = points[0].t_c
    for previous, current in zip(points, points[1:]):
        drop = previous.h_kj_kg - current.h_kj_kg
        if drop <= 0 or current.t_c > previous_temp + 1e-7:
            raise ValueError("CoolProp: изобарный профиль конденсации смеси вышел за пределы модели охлаждения.")
        next_temp = min(previous_temp, current.t_c)  # suppress flash roundoff at nearly equal temperatures
        segments.append(CondenserZone(zones[1].name, previous_temp, next_temp, mass_flow * drop))
        previous_temp = next_temp
    segments.append(zones[2])
    return tuple(segments)


def _fluid_backend():
    try:
        import CoolProp
        import CoolProp.CoolProp as CP
    except ImportError as error:
        raise RuntimeError("CoolProp не установлен. Установите зависимости программы.") from error
    return CoolProp, CP


def _fluid_state(CP, fluid: str):
    if fluid not in FLUIDS:
        raise ValueError("Выберите хладагент из доступной коллекции.")
    if fluid not in BLENDS:
        return CP.AbstractState("HEOS", fluid)
    # Seed equilibrium flashes with the continuation envelope of the same .mix model.
    state = CP.AbstractState("HEOS", f"{fluid}.mix")
    state.build_phase_envelope("")
    return state


def _validate_inputs(values: CycleInput) -> None:
    if values.fluid not in FLUIDS:
        raise ValueError("Выберите хладагент из доступной коллекции.")
    regime = (values.cooling_kw, values.evap_c, values.cond_c, values.evap_superheat_k,
              values.suction_superheat_k, values.subcool_k, values.eta_is)
    if not all(math.isfinite(value) for value in regime):
        raise ValueError("Укажите конечные числовые значения параметров цикла.")
    if min(values.cooling_kw, values.evap_superheat_k, values.suction_superheat_k, values.subcool_k) < 0:
        raise ValueError("Холодопроизводительность, перегрев и переохлаждение задаются неотрицательными.")
    if values.evap_c >= values.cond_c:
        raise ValueError("Температура конденсации должна превышать температуру кипения.")
    if not 0 < values.eta_is <= 1:
        raise ValueError("Изоэнтропный КПД задаётся долей от 0 до 1, исключая 0.")


def solve_cycle(inputs: CycleInput) -> Cycle:
    """Use HEOS throughout, with input saturation temperatures defined at dew points."""
    _validate_inputs(inputs)
    coolprop, CP = _fluid_backend()
    fluid = _fluid_state(CP, inputs.fluid)
    is_blend = inputs.fluid in BLENDS
    t_evap = inputs.evap_c + 273.15
    t_cond = inputs.cond_c + 273.15
    if not fluid.Ttriple() < t_evap < t_cond < fluid.T_critical():
        raise ValueError("Температуры кипения и конденсации должны лежать между тройной и критической точками.")
    def snapshot(label: str) -> StatePoint:
        quality = fluid.Q()
        mass_quality = fluid.Qmass() if is_blend and 0 <= quality <= 1 else quality
        return StatePoint(label, DESCRIPTIONS[label], fluid.T() - 273.15, fluid.p() / 1000,
                          fluid.hmass() / 1000, fluid.smass() / 1000,
                          mass_quality if 0 <= mass_quality <= 1 else None, fluid.rhomass())

    def state_at(label: str, pair: int, first: float, second: float, phase: int | None = None) -> StatePoint:
        if phase is not None:
            fluid.specify_phase(phase)
        try:
            fluid.update(pair, first, second)
            return snapshot(label)
        except ValueError as error:
            raise ValueError(f"CoolProp: состояние {label} вне применимости модели — {error}") from error
        finally:
            if phase is not None:
                fluid.unspecify_phase()

    def duplicate(point: StatePoint, label: str) -> StatePoint:
        return StatePoint(label, DESCRIPTIONS[label], point.t_c, point.p_kpa, point.h_kj_kg,
                          point.s_kj_kgk, point.quality, point.density_kg_m3)

    evap_sat = state_at("1", CP.QT_INPUTS, 1, t_evap)
    p_evap = evap_sat.p_kpa * 1000
    evaporator_outlet = evap_sat
    if inputs.evap_superheat_k > 0:
        evaporator_outlet = state_at("1e", CP.PT_INPUTS, p_evap, t_evap + inputs.evap_superheat_k,
                                    CP.iphase_gas)
    suction = duplicate(evaporator_outlet, "1′")
    if inputs.suction_superheat_k > 0:
        suction = state_at("1′", CP.PT_INPUTS, p_evap,
                           t_evap + inputs.evap_superheat_k + inputs.suction_superheat_k,
                           CP.iphase_gas)

    saturated_vapor = state_at("2″", CP.QT_INPUTS, 1, t_cond)
    p_cond = saturated_vapor.p_kpa * 1000
    if is_blend:
        saturated_liquid = state_at("3", CP.PQ_INPUTS, p_cond, 0)
    else:
        saturated_liquid = state_at("3", CP.QT_INPUTS, 0, t_cond)
    t_liquid = saturated_liquid.t_c + 273.15 - inputs.subcool_k
    if t_liquid <= fluid.Ttriple():
        raise ValueError("Температура жидкости перед вентилем вышла ниже допустимой границы модели.")
    isentropic = state_at("2s", CP.PSmass_INPUTS, p_cond, suction.s_kj_kgk * 1000)
    discharge_h = suction.h_kj_kg + (isentropic.h_kj_kg - suction.h_kj_kg) / inputs.eta_is
    discharge = state_at("2", CP.HmassP_INPUTS, discharge_h * 1000, p_cond)
    liquid = duplicate(saturated_liquid, "3′")
    if inputs.subcool_k > 0:
        liquid = state_at("3′", CP.PT_INPUTS, p_cond, t_liquid, CP.iphase_liquid)
    valve = state_at("4", CP.HmassP_INPUTS, liquid.h_kj_kg * 1000, p_evap)
    if valve.quality is None:
        raise ValueError("После вентиля ожидается состояние на линии насыщения или внутри двухфазной области.")

    states = {"1": evap_sat}
    if inputs.suction_superheat_k > 0 and inputs.evap_superheat_k > 0:
        states["1e"] = evaporator_outlet
    elif inputs.suction_superheat_k > 0:
        states["1e"] = duplicate(evap_sat, "1e")
    states.update((point.label, point) for point in (suction, isentropic, discharge, saturated_vapor,
                                                     saturated_liquid, liquid, valve))
    condensation_points = ()
    if is_blend:
        inside = tuple(state_at("2″", CP.PQ_INPUTS, p_cond, index / _CONDENSATION_INTERVALS)
                       for index in range(_CONDENSATION_INTERVALS - 1, 0, -1))
        condensation_points = (saturated_vapor, *inside, saturated_liquid)
    source = f"CoolProp {coolprop.__version__} · HEOS"
    if is_blend:
        source += f" · {inputs.fluid}.mix"
    return _assemble_cycle(inputs, source, states, condensation_points)


def reference_cycle() -> Cycle:
    """Frozen control case, workbook Расчёт R134a rows 15–22, 5 K and η=0.90."""
    rows = (
        ("1", 2.5, 320.465, 400.25, 1.72645, 0.0635, 1.0),
        ("1′", 7.5, 320.465, 404.7663064, 1.742525906, 0.0651398499261915, None),
        ("2s", 60.46429142759408, 1352.44, 435.53436093600914, 1.742525906, 0.01581002613556272, None),
        ("2", 63.427629119736885, 1352.44, 438.9530336622324, 1.7527641829933722, 0.01613405270794046, None),
        ("2″", 51.0, 1352.44, 424.2, 1.7082, 0.0147, 1.0),
        ("3", 51.0, 1352.44, 273.5, 1.2432, 0.0009, 0.0),
        ("3′", 46.0, 1352.44, 265.7, 1.2195, 0.0009, None),
        ("4", 2.5, 320.465, 265.7, 1.2383731208735398, 0.020654469273743016, 0.31665820213306245),
    )
    states = {label: StatePoint(label, DESCRIPTIONS[label], temp, press, enthalpy, entropy, quality, 1 / volume)
              for label, temp, press, enthalpy, entropy, volume, quality in rows}
    return _assemble_cycle(CycleInput(), "Контрольный расчёт Excel · таблицы DuPont", states)


def saturation_pressure_kpa(fluid: str, t_c: float, quality: int) -> float:
    """Return absolute pressure for the bubble (0) or dew (1) boundary."""
    if quality not in (0, 1) or not math.isfinite(t_c):
        raise ValueError("Для границы насыщения задайте температуру и долю пара 0 или 1.")
    _, CP = _fluid_backend()
    state = _fluid_state(CP, fluid)
    state.update(CP.QT_INPUTS, quality, t_c + 273.15)
    return state.p() / 1000


def saturation_temperatures_c(fluid: str, p_kpa: float) -> tuple[float, float]:
    """Return (bubble, dew) temperatures at the specified absolute pressure."""
    if not math.isfinite(p_kpa) or p_kpa <= 0:
        raise ValueError("Для границ насыщения задайте положительное абсолютное давление.")
    _, CP = _fluid_backend()
    state = _fluid_state(CP, fluid)
    state.update(CP.PQ_INPUTS, p_kpa * 1000, 0)
    bubble = state.T() - 273.15
    state.update(CP.PQ_INPUTS, p_kpa * 1000, 1)
    return bubble, state.T() - 273.15


@lru_cache(maxsize=8)
def saturation_envelope(fluid: str, samples: int = 121) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Return saturated-liquid and vapor curves as pairs (h, absolute p)."""
    if fluid not in FLUIDS or samples < 2:
        raise ValueError("Укажите доступный хладагент и минимум две отметки диаграммы.")
    _, CP = _fluid_backend()
    state = _fluid_state(CP, fluid)
    if fluid in BLENDS:
        envelope = state.get_phase_envelope_data()
        molar_mass = state.molar_mass()
        # The continuation stores the specified bulk composition on the y branch throughout.
        # After the crest that same branch represents saturated liquid instead of saturated vapor.
        bubble, dew = [], []
        for quality, pressure, hmolar in zip(envelope.Q, envelope.p, envelope.hmolar_vap):
            (dew if quality == 1 else bubble).append((hmolar / molar_mass / 1000, pressure / 1000))
        return tuple(reversed(bubble)), tuple(dew)
    t_min, t_max = state.Ttriple() + 0.1, state.T_critical() - 0.02
    curves = []
    for quality in (0, 1):
        points = []
        for i in range(samples):
            temperature = t_min + (t_max - t_min) * i / (samples - 1)
            state.update(CP.QT_INPUTS, quality, temperature)
            points.append((state.hmass() / 1000, state.p() / 1000))
        curves.append(tuple(points))
    return tuple(curves)


# DuPont HFC-134a SI, §§ 1 and 3. MBWR coefficients b1 to b32.
_DUPONT_MBWR = (
    0.0, -0.065455235227, 5.8893751817, -137.61788409, 22693.168845, -2926261.3296,
    -0.0001192377619, -2.7214194543, 1629.525368, 729422.03182, -0.00011724519115,
    0.86864510013, -306.60168246, -0.025664047742, -2.4381835971, -316.03163961,
    0.34321651521, -0.010154368796, 1.1734233787, -0.027301766113, -663385.02898,
    -64754799.101, -37295.219382, 1261473589.9, -647.4220007, 123624.50399,
    -1.5699196293, -518489.32204, -0.081396321392, 30.325168842, 0.00013399042297,
    -0.15856192849, 9.0679583743,
)


def _dupont_mbwr_pressure(t_c: float, density_kg_m3: float) -> float:
    t = t_c + 273.15
    volume = 102.03 / density_kg_m3  # L/mol
    b = _DUPONT_MBWR
    a = (
        0.0, 0.08314471 * t,
        b[1] * t + b[2] * math.sqrt(t) + b[3] + b[4] / t + b[5] / t**2,
        b[6] * t + b[7] + b[8] / t + b[9] / t**2,
        b[10] * t + b[11] + b[12] / t,
        b[13], b[14] / t + b[15] / t**2, b[16] / t,
        b[17] / t + b[18] / t**2, b[19] / t**2,
        b[20] / t**2 + b[21] / t**3, b[22] / t**2 + b[23] / t**4,
        b[24] / t**2 + b[25] / t**3, b[26] / t**2 + b[27] / t**4,
        b[28] / t**2 + b[29] / t**3, b[30] / t**2 + b[31] / t**3 + b[32] / t**4,
    )
    head = math.fsum(a[n] / volume**n for n in range(1, 10))
    tail = math.fsum(a[n] / volume**(2 * n - 17) for n in range(10, 16))
    return 100 * (head + math.exp(-(0.199334 / volume)**2) * tail)


def _dupont_saturation_pressure(t_c: float) -> float:
    t = t_c + 273.15
    above = 376.1111 - t
    return 10 ** (40.69889 - 2362.540 / t - 13.06883 * math.log10(t)
                  + 0.007616005 * t + 0.2342564 * above / t * math.log10(above))


def dupont_pressure_checks(cycle: Cycle) -> tuple[PressureCheck, ...]:
    """Cross-check absolute p with DuPont equations at the calculated states."""
    if cycle.inputs.fluid != "R134a":
        return ()
    rows = []
    for key, name in (("1", "Кипение · корреляция насыщения"), ("2″", "Конденсация · корреляция насыщения"),
                      ("1′", "Всасывание · уравнение MBWR"), ("2", "Нагнетание · уравнение MBWR")):
        point = cycle.states[key]
        if key in ("1", "2″"):
            pressure = _dupont_saturation_pressure(point.t_c)
        else:
            if point.density_kg_m3 is None:
                continue
            pressure = _dupont_mbwr_pressure(point.t_c, point.density_kg_m3)
        rows.append(PressureCheck(name, pressure, point.p_kpa, 100 * (pressure / point.p_kpa - 1)))
    return tuple(rows)
