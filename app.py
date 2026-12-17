from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

import streamlit as st

from diagrams import (
    cascade_chart, coil_chart, composite_chart, feasibility_chart, local_chart, network_chart,
    ph_chart, pinch_analysis,
)
from refrigerant import (
    BLENDS, FLUIDS, CycleInput, dupont_pressure_checks, reference_cycle, saturation_envelope,
    saturation_pressure_kpa, saturation_temperatures_c, solve_cycle,
)
from thermal import AirUnit, Coolant, WATER, check_graph, find_graph, glycol_coolant, profile_from_zones


APP_DIR = Path(__file__).resolve().parent
DESIGN = "Найти график"
CHECK = "Проверить график"
COOLANT_OPTIONS = {
    "water": "Вода",
    "MEG": "Этиленгликоль",
    "MPG": "Пропиленгликоль",
    "custom": "Свой теплоноситель",
}
AIR_COLUMNS = ("Установка", "Расход, м³/ч", "Вход, °C", "Цель, °C")
DEFAULT_AIR = [
    dict(zip(AIR_COLUMNS, ("П6", 2340.0, -26.0, 19.0))),
    dict(zip(AIR_COLUMNS, ("П8.1", 28020.0, -3.25, 19.0))),
]
# ГОСТ Р ИСО 17584—2015. Давления при 50 °C, кПа абс.
REFERENCE_PRESSURES = {"R134a": (25, 1317.9), "R22": (13, 1942.7), "R32": (16, 3141.2)}
# Температуры насыщенной жидкости и пара при 2000 кПа абс., °C.
REFERENCE_TEMPERATURES = {
    "R410A": (40, 32.22, 32.34),
    "R407C": (37, 45.59, 50.25),
    "R507A": (43, 42.83, 42.87),
}


@dataclass(frozen=True)
class Job:
    cycle_input: CycleInput
    units: tuple[AirUnit, ...]
    mode: str
    delta: float
    supply: float
    return_c: float
    hot_approach: float
    air_approach: float
    medium: Coolant = WATER


def number(value: float | None, decimals: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


def air_units(table: list[dict], approach: float) -> tuple[AirUnit, ...]:
    units = []
    names = set()
    for index, row in enumerate(table, 1):
        name, flow, inlet, target = (row.get(column) for column in AIR_COLUMNS)
        values = (flow, inlet, target)
        if not name and all(value is None for value in values):
            continue
        if not str(name or "").strip() or any(value is None or not math.isfinite(float(value)) for value in values):
            raise ValueError(f"Заполните название, расход и обе температуры в строке {index}.")
        name = str(name).strip()
        if name.casefold() in names:
            raise ValueError(f"Название «{name}» повторяется. Задайте каждому калориферу своё имя.")
        names.add(name.casefold())
        if float(flow) < 0 or float(target) < float(inlet):
            raise ValueError(f"«{name}» Проверьте расход и температуры для режима нагрева.")
        units.append(AirUnit(name, float(inlet), float(target), float(flow), approach))
    return tuple(units)


def coolant_number(column, label: str, key: str, default: float, **options) -> float:
    # Streamlit discards a widget key when its control is hidden. Keep the last value separately.
    widget_key = f"_{key}"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state.get(key, default)
    value = column.number_input(label, key=widget_key, **options)
    st.session_state[key] = value
    return value


def coolant_input() -> Coolant:
    with st.container(border=True):
        heading, selector = st.columns([1, 1.15], vertical_alignment="center")
        heading.markdown("**Контур теплоносителя**")
        medium_kind = selector.selectbox(
            "Теплоноситель", tuple(COOLANT_OPTIONS), format_func=COOLANT_OPTIONS.__getitem__,
            key="coolant_kind", label_visibility="collapsed",
        )
        if medium_kind == "water":
            return WATER

        one, two = st.columns(2)
        if medium_kind == "custom":
            cp = coolant_number(one, "Теплоёмкость, кДж/(кг·К)", "custom_coolant_cp", WATER.cp_kj_kgk,
                                min_value=0.001, step=0.05, format="%.3f")
            density = coolant_number(two, "Плотность, кг/м³", "custom_coolant_density", WATER.rho_kg_m3,
                                     min_value=0.001, step=1.0, format="%.3f")
            return Coolant(COOLANT_OPTIONS[medium_kind], cp, density)

        concentration = coolant_number(one, "Концентрация, % масс.", f"{medium_kind}_concentration", 30.0,
                                       min_value=0.0, max_value=60.0, step=1.0)
        reference = coolant_number(two, "Опорная температура, °C", f"{medium_kind}_reference", 30.0,
                                   step=1.0, help="При этой температуре вычисляются постоянные свойства раствора.")
        return glycol_coolant(medium_kind, concentration, reference)


def coolant_source(medium: Coolant) -> str:
    if medium.kind in ("MEG", "MPG"):
        return f"CoolProp INCOMP::{medium.kind}, 1 бар абс."
    if medium == WATER:
        return "Принятые постоянные свойства воды"
    return "Ввод пользователя"


def coolant_summary(medium: Coolant) -> str:
    fields = [COOLANT_OPTIONS.get(medium.kind, medium.name)]
    if medium.concentration_pct is not None:
        fields.append(f"{number(medium.concentration_pct, 1)} % масс.")
    if medium.reference_c is not None:
        fields.append(f"свойства при {number(medium.reference_c, 1)} °C")
    fields.extend((f"cₚ = {number(medium.cp_kj_kgk, 3)} кДж/(кг·К)",
                   f"ρ = {number(medium.rho_kg_m3, 1)} кг/м³"))
    return " · ".join(fields)


def input_panel() -> Job | None:
    st.subheader("Исходные данные")
    mode = st.segmented_control("Режим расчёта", [DESIGN, CHECK], default=DESIGN, width="stretch") or DESIGN
    medium = None
    medium_error = None
    try:
        medium = coolant_input()
    except (ValueError, RuntimeError) as exc:
        medium_error = str(exc)
        st.error(medium_error)
    previous_job = st.session_state.get("job")
    if medium is not None and previous_job is not None and medium != previous_job.medium:
        st.caption("Нажмите «Рассчитать», чтобы применить свойства теплоносителя.")

    with st.form("inputs", border=True):
        st.markdown("**Холодильная машина**")
        fluid = st.selectbox("Хладагент", list(FLUIDS), format_func=FLUIDS.__getitem__)
        cooling = st.number_input("Холодопроизводительность, кВт", min_value=0.0, value=952.0, step=10.0)
        one, two = st.columns(2)
        evap = one.number_input("Кипение, °C", value=2.5, step=0.5,
                                help="Температура насыщенного пара на выходе из зоны кипения. Для смеси это точка росы.")
        cond = two.number_input("Конденсация, °C", value=51.0, step=0.5,
                                help="Температура начала конденсации. Для смеси это точка росы.")
        with st.expander("Перегрев, переохлаждение и КПД"):
            evap_sh = st.number_input("Перегрев в испарителе, К", min_value=0.0, value=5.0, step=0.5)
            suction_sh = st.number_input("Перегрев после испарителя, К", min_value=0.0, value=0.0, step=0.5)
            subcool = st.number_input("Переохлаждение, К", min_value=0.0, value=5.0, step=0.5,
                                      help="Для смеси отсчитывается от температуры насыщенной жидкости при давлении конденсации.")
            eta = st.number_input("Изоэнтропный КПД", min_value=0.01, max_value=1.0, value=0.90, step=0.01)

        st.markdown("**Приточные установки**")
        table = st.data_editor(
            DEFAULT_AIR, key="air_input", num_rows="dynamic", hide_index=True, width="stretch",
            height=142, column_config={
                AIR_COLUMNS[0]: st.column_config.TextColumn(AIR_COLUMNS[0], width=98, required=True, max_chars=24),
                AIR_COLUMNS[1]: st.column_config.NumberColumn("м³/ч", help="Расход приточного воздуха", width=82,
                                                            min_value=0, format="%.0f", required=True),
                AIR_COLUMNS[2]: st.column_config.NumberColumn(AIR_COLUMNS[2], width=79, format="%.2f", required=True),
                AIR_COLUMNS[3]: st.column_config.NumberColumn(AIR_COLUMNS[3], width=78, format="%.2f", required=True),
            },
        )
        st.caption("В примере для П8.1 вход задан после роторного рекуператора.")

        st.markdown("**Температурный график контура**")
        if mode == DESIGN:
            delta = st.number_input("Перепад температур теплоносителя, К", min_value=0.1, value=20.0, step=1.0)
            supply, return_c = 55.0, 35.0
        else:
            one, two = st.columns(2)
            supply = one.number_input("Подача, °C", value=55.0, step=0.5)
            return_c = two.number_input("Обратка, °C", value=35.0, step=0.5)
            delta = supply - return_c
        one, two = st.columns(2)
        hot_approach = one.number_input("Напор утилизатора, К", min_value=0.1, value=5.0, step=0.5)
        air_approach = two.number_input("Напор калориферов, К", min_value=0.1, value=5.0, step=0.5)
        submit = st.form_submit_button("Рассчитать", type="primary", width="stretch")

    if submit or "job" not in st.session_state or mode != st.session_state.get("shown_mode"):
        st.session_state.shown_mode = mode
        try:
            if medium is None:
                raise ValueError(medium_error or "Проверьте свойства теплоносителя.")
            if delta <= 0:
                raise ValueError("Температура подачи должна быть выше температуры обратки.")
            inputs = CycleInput(fluid, cooling, evap, cond, evap_sh, suction_sh, subcool, eta)
            st.session_state.job = Job(inputs, air_units(table, air_approach), mode, delta,
                                       supply, return_c, hot_approach, air_approach, medium)
            st.session_state.pop("input_error", None)
        except ValueError as exc:
            st.session_state.input_error = str(exc)
    if error := st.session_state.get("input_error"):
        if error != medium_error:
            st.error(error)
        return None
    return st.session_state.get("job")


@st.cache_data(show_spinner=False, scope="session", max_entries=8, ttl=1800)
def calculate(job: Job):
    cycle = solve_cycle(job.cycle_input)
    profile = profile_from_zones(cycle.thermal_zones)
    if job.mode == CHECK:
        result = check_graph(profile, job.units, job.supply, job.return_c, job.hot_approach, medium=job.medium)
    else:
        result = find_graph(profile, job.units, job.delta, job.hot_approach, medium=job.medium)
    cascade = pinch_analysis(cycle.thermal_zones, job.units, job.hot_approach + job.air_approach)
    return cycle, profile, result, cascade


@st.cache_data(show_spinner=False)
def envelope(fluid: str):
    return saturation_envelope(fluid)


def hero() -> None:
    st.html(
        '<div class="appbar"><div class="brand"><div class="brand-mark" aria-hidden="true">'
        '<i></i><i></i><i></i></div>Термоконтур</div><div class="app-mode">Предпроектный расчёт</div></div>'
        '<div class="workspace-hero"><div><h1>Утилизация теплоты</h1>'
        '<p>Расчёт отбора теплоты конденсации для нагрева приточного воздуха</p></div>'
        '<div class="route" aria-label="Хладагент — теплоноситель — воздух">'
        '<div class="route-node" style="--node-color:#ff916b"><small>Источник</small><strong>Хладагент</strong></div>'
        '<span aria-hidden="true">→</span>'
        '<div class="route-node" style="--node-color:#39d9bc"><small>Теплоноситель</small><strong>Контур</strong></div>'
        '<span aria-hidden="true">→</span>'
        '<div class="route-node" style="--node-color:#74afff"><small>Потребитель</small><strong>Воздух</strong></div>'
        '</div></div>'
    )


def kpis(result) -> None:
    supply = f"{number(result.supply_c)} / {number(result.return_c)}" if result.supply_c is not None else "—"
    values = (
        ("Утилизация", number(result.recovered_kw), "кВт", "Передано в калориферы"),
        ("Подача / обратка", supply, "°C", "Промежуточный контур"),
        ("Расход теплоносителя", number(result.flow_m3h), "м³/ч", f"{number(result.mass_flow_kg_s, 3)} кг/с"),
        ("Догрев", number(result.backup_kw), "кВт", "Остаток нагрузки приточек"),
    )
    cards = "".join(
        f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">'
        f'{value} <span class="metric-unit">{unit}</span></div><div class="metric-detail">{detail}</div></div>'
        for label, value, unit, detail in values
    )
    st.html(f'<div class="metric-row">{cards}</div>')


def status_line(result) -> None:
    if result.demand_kw <= 1e-6:
        message = "Нагрузка на калориферы равна нулю. Отбор теплоты отсутствует."
    elif result.recovered_kw <= 1e-6:
        message = "В этом режиме теплоту передать нельзя при заданных температурных ограничениях."
    elif result.backup_kw > 1e-3:
        message = f"Нужно {number(result.backup_kw)} кВт догрева. "
    else:
        message = "Расчётная нагрузка калориферов покрыта полностью. "
    if result.recovered_kw > 1e-6:
        message += f"Минимальный напор утилизатора {number(result.recovery_min_gap_k)} К"
        if result.recovery_limit_label:
            message += f" · {result.recovery_limit_label}"
        message += "."
    limited = " limited" if result.backup_kw > 1e-3 else ""
    st.html(f'<div class="result-note{limited}">{escape(message)}</div>')


def show_plot(figure, key: str) -> None:
    st.plotly_chart(figure, key=key, width="stretch", theme=None, config={
        "displaylogo": False,
        "responsive": True,
        "toImageButtonOptions": {"format": "png", "filename": key, "scale": 2},
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    })


def branch_rows(result, medium: Coolant | None = None) -> list[dict]:
    def rounded(value):
        return None if value is None else round(value, 3)

    medium_values = {} if medium is None else {
        "Теплоноситель": medium.name,
        "Концентрация, % масс.": medium.concentration_pct,
        "Опорная температура, °C": medium.reference_c,
        "Теплоёмкость, кДж/(кг·К)": round(medium.cp_kj_kgk, 6),
        "Плотность, кг/м³": round(medium.rho_kg_m3, 3),
        "Источник свойств": coolant_source(medium),
    }
    return [{
        "Установка": coil.name, "Потребность, кВт": rounded(coil.demand_kw),
        "Получено, кВт": rounded(coil.duty_kw), "Догрев, кВт": rounded(coil.backup_kw),
        "Воздух на входе, °C": rounded(coil.inlet_c), "Воздух на выходе, °C": rounded(coil.outlet_c),
        "Цель, °C": rounded(coil.target_c), "Теплоноситель, кг/с": rounded(coil.mass_flow_kg_s),
        "Теплоноситель, м³/ч": rounded(coil.flow_m3h),
        "Мин. напор, К": rounded(coil.min_gap_k), "UA, кВт/К": rounded(coil.ua_kw_k),
        **medium_values,
    } for coil in result.coils]


def state_rows(cycle) -> list[dict]:
    return [{
        "Точка": point.label, "Состояние": point.description, "t, °C": round(point.t_c, 3),
        "p абс., кПа": round(point.p_kpa, 3), "h, кДж/кг": round(point.h_kj_kg, 4),
        "s, кДж/(кг·К)": round(point.s_kj_kgk, 5),
        "Доля пара x": round(point.quality, 5) if point.quality is not None else None,
    } for point in cycle.states.values()]


def condensation_summary(cycle) -> str:
    dew = cycle.states["2″"].t_c
    bubble = cycle.states["3"].t_c
    return (f"Начало конденсации {number(dew)} °C · окончание {number(bubble)} °C · "
            f"температурный глайд {number(dew - bubble)} К")


@st.cache_data(show_spinner=False)
def gost_saturation_check(fluid: str) -> tuple[str, list[dict]]:
    if fluid in REFERENCE_PRESSURES:
        table, reference = REFERENCE_PRESSURES[fluid]
        condition = "при 50 °C"
        rows = [("Давление насыщения, кПа абс.", saturation_pressure_kpa(fluid, 50.0, 1), reference)]
    else:
        table, ref_bubble, ref_dew = REFERENCE_TEMPERATURES[fluid]
        bubble, dew = saturation_temperatures_c(fluid, 2000.0)
        condition = "при 2 000 кПа абс."
        rows = [("Температура насыщенной жидкости, °C", bubble, ref_bubble),
                ("Температура насыщенного пара, °C", dew, ref_dew)]
    return f"ГОСТ Р ИСО 17584—2015, таблица {table} · свойства насыщения {condition}", [
        {"Параметр": label, "CoolProp": round(computed, 4), "Таблица": reference,
         "Разность": round(computed - reference, 4)}
        for label, computed, reference in rows
    ]


def download_csv(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
    writer.writeheader()
    for row in rows:
        safe = {}
        for field, value in row.items():
            if isinstance(value, float):
                value = str(value).replace(".", ",")
            elif isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
                value = "'" + value
            safe[field] = value
        writer.writerow(safe)
    return stream.getvalue().encode("utf-8-sig")


def report_html(job, cycle, profile, result, analysis, saturation) -> bytes:
    figures = [
        ("Область допустимых графиков", feasibility_chart(profile, job.units, result, job.delta, job.hot_approach, printable=True)),
        ("Температурный профиль утилизатора", local_chart(result, printable=True)),
        ("Композитные кривые", composite_chart(analysis, printable=True)),
        ("Композитные кривые на сдвинутой шкале", composite_chart(analysis, shifted=True, printable=True)),
        ("Тепловой каскад", cascade_chart(analysis, printable=True)),
        ("Сеточная диаграмма", network_chart(cycle.zones, result, printable=True)),
        ("Холодильный цикл", ph_chart(cycle, saturation, printable=True)),
    ]
    out = [
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Термоконтур · расчёт</title>',
        '<style>body{font:15px system-ui;margin:32px auto;max-width:1180px;padding:0 20px;color:#14304a}'
        'table{border-collapse:collapse;font-size:13px;width:100%}td,th{border:1px solid #c8d6df;padding:7px;text-align:left}'
        'h2{border-top:1px solid #cedce3;padding-top:12px}@media print{section{break-inside:avoid}}</style>',
        '<h1>Термоконтур · расчёт утилизации теплоты</h1>',
        f'<p>{escape(job.mode)} · {escape(cycle.source)} · {escape(job.cycle_input.fluid)}</p>',
        f'<p>Утилизация <b>{number(result.recovered_kw)} кВт</b> · Догрев {number(result.backup_kw)} кВт · '
        f'Подача / обратка {number(result.supply_c)} / {number(result.return_c)} °C · '
        f'Расход теплоносителя {number(result.flow_m3h)} м³/ч ({number(result.mass_flow_kg_s, 3)} кг/с) · '
        f'Остаточный отвод {number(result.reject_kw)} кВт</p>',
        f'<p>{escape(coolant_summary(job.medium))} · {escape(coolant_source(job.medium))}. '
        'В расчёте используются постоянные теплоёмкость и плотность теплоносителя.</p>',
        f'<p>Заданные минимальные напоры — {number(job.hot_approach)} К в утилизаторе '
        f'и {number(job.air_approach)} К в калориферах. Распределение по ветвям пропорционально их нагрузкам.</p>',
    ]
    if job.cycle_input.fluid in BLENDS:
        out.append(f'<p>{escape(condensation_summary(cycle))}.</p>')
    reference_title, reference_rows = gost_saturation_check(cycle.inputs.fluid)
    for title, rows in (("Нагрузки и условия подбора калориферов", branch_rows(result)),
                        ("Точки цикла", state_rows(cycle)), (reference_title, reference_rows)):
        if not rows:
            continue
        out.append(f'<h2>{escape(title)}</h2><table><thead><tr>')
        out.extend(f'<th>{escape(key)}</th>' for key in rows[0])
        out.append('</tr></thead><tbody>')
        for row in rows:
            out.append('<tr>' + ''.join(f'<td>{escape(str(value if value is not None else "—"))}</td>' for value in row.values()) + '</tr>')
        out.append('</tbody></table>')
    for index, (title, fig) in enumerate(figures):
        out.append(f'<section><h2>{title}</h2>')
        out.append(fig.to_html(full_html=False, include_plotlyjs=index == 0, config={"displaylogo": False}))
        out.append('</section>')
    out.append('</html>')
    return "\n".join(out).encode("utf-8")


def validation_tab(cycle) -> None:
    st.markdown("**Тепловой баланс**")
    st.write(f"Невязка $Q_к-Q_0-N-Q_{{вс}}$ составляет {number(cycle.balance_error_kw, 8)} кВт. "
             f"Внешний теплоприток на всасывании — {number(cycle.suction_gain_kw)} кВт.")
    reference_title, reference_rows = gost_saturation_check(cycle.inputs.fluid)
    st.markdown("**Контрольная точка свойств**")
    st.caption(reference_title)
    st.dataframe(reference_rows, hide_index=True, width="stretch")
    if cycle.inputs.fluid == "R134a":
        st.markdown("**Уравнения из таблиц DuPont**")
        st.caption("Сверка давления насыщения и давления пара по MBWR. Для MBWR плотность берётся из CoolProp.")
        checks = dupont_pressure_checks(cycle)
        if checks:
            st.dataframe([{
                "Участок": row.label, "DuPont, кПа": round(row.calc_kpa, 4),
                "CoolProp, кПа": round(row.reference_kpa, 4), "Отклонение, %": round(row.deviation_pct, 5),
            } for row in checks], hide_index=True, width="stretch")

    baseline = reference_cycle()
    if cycle.inputs == baseline.inputs:
        st.markdown("**Сверка с исходным Excel для П6 и П8.1**")
        st.caption("Сопоставление вычислительных моделей при одинаковых вводных. Табличные свойства и интерполяция Excel дают собственные значения.")
        comparisons = (
            ("Расход R134a, кг/с", cycle.mass_flow_kg_s, baseline.mass_flow_kg_s),
            ("Энтальпия нагнетания, кДж/кг", cycle.states["2"].h_kj_kg, baseline.states["2"].h_kj_kg),
            ("Температура нагнетания, °C", cycle.states["2"].t_c, baseline.states["2"].t_c),
            ("Мощность сжатия, кВт", cycle.compressor_kw, baseline.compressor_kw),
            ("Снятие перегрева, кВт", cycle.zones[0].duty_kw, baseline.zones[0].duty_kw),
            ("Теплота конденсатора, кВт", cycle.condenser_kw, baseline.condenser_kw),
            ("COP", cycle.cop, baseline.cop),
        )
        st.dataframe([{
            "Показатель": label, "CoolProp": round(live, 4), "Excel": round(ref, 4), "Разность": round(live-ref, 4),
        } for label, live, ref in comparisons], hide_index=True, width="stretch")
    elif cycle.inputs.fluid == "R134a":
        st.caption("Контрольный расчёт Excel доступен для исходных настроек цикла R134a.")


def result_panel(job: Job) -> None:
    try:
        with st.spinner("Рассчитываем тепловые потоки…"):
            cycle, profile, result, analysis = calculate(job)
            saturation = envelope(job.cycle_input.fluid)
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return

    st.subheader(f"Тепловой баланс · {cycle.inputs.fluid}")
    kpis(result)
    st.caption(coolant_summary(job.medium))
    status_line(result)
    printable = st.toggle("Светлое оформление графиков", value=False, help="Для экспорта в статью или отчёт")
    graph, pinch, network, cycle_tab, checks = st.tabs([
        "График контура", "Пинч-анализ", "Сеточная диаграмма", "Цикл lg p–h", "Проверка расчёта",
    ])
    with graph:
        if result.supply_min_c is not None and result.supply_max_c is not None:
            st.caption(f"При передаваемой мощности допустимая подача {number(result.supply_min_c)}–{number(result.supply_max_c)} °C. "
                       f"Расчётная проводимость утилизатора {number(result.ua_recovery_kw_k)} кВт/К.")
        show_plot(feasibility_chart(profile, job.units, result, job.delta, job.hot_approach, printable=printable), "область-графиков")
        show_plot(local_chart(result, printable=printable), "профиль-утилизатора")

    with pinch:
        st.caption(f"Цель по внешним потокам при ΔTmin = {number(job.hot_approach + job.air_approach)} К. "
                   "Локальные ограничения проверяются на вкладке «График контура».")
        a, b, c = st.columns(3)
        a.metric("Цель рекуперации", f"{number(analysis.recovered_kw)} кВт")
        b.metric("Внешний нагрев", f"{number(analysis.hot_utility_kw)} кВт")
        c.metric("Внешнее охлаждение", f"{number(analysis.cold_utility_kw)} кВт")
        shifted = st.checkbox("Сдвинутая температурная шкала")
        show_plot(composite_chart(analysis, shifted=shifted, printable=printable), "композитные-кривые")
        show_plot(cascade_chart(analysis, printable=printable), "тепловой-каскад")

    with network:
        show_plot(network_chart(cycle.zones, result, printable=printable), "сетевая-диаграмма")
        rows = branch_rows(result)
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        active = [coil.name for coil in result.coils if coil.duty_kw > 1e-6]
        if active:
            with st.expander("Температурный профиль калорифера"):
                coil = st.selectbox("Выберите установку", active)
                show_plot(coil_chart(result, coil, printable=printable), "профиль-калорифера")
        st.caption(f"Штатный конденсатор — {number(result.reject_kw)} кВт. "
                   f"Суммарная требуемая проводимость аппаратов — {number(result.ua_total_kw_k)} кВт/К.")

    with cycle_tab:
        a, b, c = st.columns(3)
        a.metric("Теплота конденсатора", f"{number(cycle.condenser_kw)} кВт")
        b.metric("Мощность сжатия", f"{number(cycle.compressor_kw)} кВт")
        c.metric("COP цикла", number(cycle.cop, 3))
        st.caption(cycle.source)
        if cycle.inputs.fluid in BLENDS:
            st.caption(condensation_summary(cycle))
        show_plot(ph_chart(cycle, saturation, printable=printable), "цикл-lg-p-h")
        st.dataframe(state_rows(cycle), hide_index=True, width="stretch")

    with checks:
        validation_tab(cycle)

    st.subheader("Отчёт")
    a, b = st.columns(2)
    a.download_button("Скачать отчёт с графиками · HTML",
                      lambda: report_html(job, cycle, profile, result, analysis, saturation),
                      "Термоконтур — расчёт.html", "text/html", width="stretch", on_click="ignore")
    if rows:
        b.download_button("Скачать нагрузки по ветвям · CSV", download_csv(branch_rows(result, job.medium)),
                          "Термоконтур — ветви.csv", "text/csv", width="stretch", on_click="ignore")


def main() -> None:
    st.set_page_config(page_title="Термоконтур · утилизация теплоты", page_icon="⚡", layout="wide")
    st.html(f"<style>{(APP_DIR / 'style.css').read_text(encoding='utf-8')}</style>")
    hero()
    left, right = st.columns([1.13, 2.45], gap="large")
    with left:
        job = input_panel()
    with right:
        if job is not None:
            result_panel(job)


if __name__ == "__main__":
    main()
