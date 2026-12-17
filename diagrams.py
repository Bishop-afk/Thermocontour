"""Pinch targets and engineering plots for the heat-recovery workbench."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from math import isfinite, log10

import plotly.graph_objects as go

from refrigerant import BLENDS


EPS = 1e-8
HOT = '#FF916B'
WATER = '#39D9BC'
AIR = '#74AFFF'
ACCENT = '#F9D47A'
INK = '#E5EDF6'
MUTED = '#9FB2C8'
PANEL = '#101D2D'
GRID = '#293B50'


@dataclass(frozen=True)
class CascadeStep:
    upper_c: float
    lower_c: float
    kind: str
    net_kw: float
    residual_kw: float


@dataclass(frozen=True)
class PinchAnalysis:
    dt_min: float
    hot_total_kw: float
    cold_total_kw: float
    recovered_kw: float
    hot_utility_kw: float
    cold_utility_kw: float
    pinch_temperatures_c: tuple[float, ...]
    steps: tuple[CascadeStep, ...]
    hot_curve: tuple[tuple[float, float], ...]
    cold_curve: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class _Stream:
    low_c: float
    high_c: float
    duty_kw: float

    @property
    def isothermal(self):
        return abs(self.high_c - self.low_c) <= EPS


def _heat_capacity(streams, a, b):
    middle = (a + b) / 2
    return sum(
        item.duty_kw / (item.high_c - item.low_c)
        for item in streams
        if not item.isothermal and item.low_c < middle < item.high_c
    )


def _phase_load(streams, t_c):
    return sum(item.duty_kw for item in streams if item.isothermal and item.low_c == t_c)


def _breakpoints(streams):
    return sorted({t for item in streams for t in (item.high_c, item.low_c)})


def _curve(streams, offset_kw):
    knots = _breakpoints(streams)
    if not knots:
        return ()
    points = []
    running_kw = offset_kw
    for i, t_c in enumerate(knots):
        if i:
            previous_c = knots[i - 1]
            running_kw += _heat_capacity(streams, previous_c, t_c) * (t_c - previous_c)
        points.append((running_kw, t_c))
        plateau_kw = _phase_load(streams, t_c)
        if plateau_kw:
            running_kw += plateau_kw
            points.append((running_kw, t_c))
    return tuple(points)


def pinch_analysis(hot_zones, air_streams, dt_min):
    """Target heat recovery between external streams using the problem table.

    The aggregate approach is independent of the two apparatus checks. Inputs
    are cycle zones (name, t_in_c, t_out_c, duty_kw) and AirUnit objects. Curve
    temperatures here are shifted; the plotting function can undo the shift.
    """
    if not isfinite(dt_min) or dt_min < 0:
        raise ValueError('Минимальный напор для композитных кривых должен быть неотрицательным.')
    half = dt_min / 2
    hot = [
        _Stream(z.t_out_c - half, z.t_in_c - half, z.duty_kw)
        for z in hot_zones
        if z.duty_kw > EPS
    ]
    cold = [
        _Stream(u.inlet_c + half, u.target_c + half, u.demand_kw)
        for u in air_streams
        if u.demand_kw > EPS
    ]
    hot_kw = sum(z.duty_kw for z in hot)
    cold_kw = sum(z.duty_kw for z in cold)
    knots = _breakpoints(hot + cold)[::-1]
    running_kw = 0.0
    raw = []

    for i, upper in enumerate(knots):
        phase = _phase_load(hot, upper) - _phase_load(cold, upper)
        if abs(phase) > EPS:
            running_kw += phase
            raw.append((upper, upper, 'Фазовый переход', phase, running_kw))
        if i + 1 < len(knots):
            lower = knots[i + 1]
            net = (_heat_capacity(hot, upper, lower) - _heat_capacity(cold, upper, lower)) * (upper - lower)
            running_kw += net
            raw.append((upper, lower, 'Интервал', net, running_kw))

    hot_utility = max([0.0, *(-item[4] for item in raw)])
    cold_utility = max(0.0, running_kw + hot_utility)
    recovered = min(hot_kw, max(0.0, cold_kw - hot_utility))
    steps = tuple(
        CascadeStep(upper, lower, kind, net, max(0.0, remaining + hot_utility))
        for upper, lower, kind, net, remaining in raw
    )
    pinch_levels = tuple(
        sorted({step.lower_c for step in steps
                if hot and cold and knots[-1] < step.lower_c < knots[0] and step.residual_kw <= EPS},
               reverse=True)
    )
    return PinchAnalysis(
        dt_min, hot_kw, cold_kw, recovered, hot_utility, cold_utility,
        pinch_levels, steps, _curve(hot, 0), _curve(cold, cold_utility),
    )


def _colors(printable):
    if printable:
        return dict(panel='#FFFFFF', grid='#DAE4ED', ink='#162738', muted='#465C71',
                    hot='#B8442C', air='#215C9A', water='#087F6F', accent='#875D06')
    return dict(panel=PANEL, grid=GRID, ink=INK, muted=MUTED,
                hot=HOT, air=AIR, water=WATER, accent=ACCENT)


def _figure(printable, x_title='', y_title='', height=420):
    colors = _colors(printable)
    figure = go.Figure()
    figure.update_layout(
        template='none', height=height, paper_bgcolor=colors['panel'], plot_bgcolor=colors['panel'],
        font=dict(family='Arial, sans-serif', color=colors['ink'], size=13),
        margin=dict(l=60, r=28, t=26, b=62),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, font=dict(size=12)),
        hoverlabel=dict(bgcolor=colors['panel'], bordercolor=colors['grid'], font_color=colors['ink']),
        xaxis=dict(title=x_title, gridcolor=colors['grid'], zerolinecolor=colors['grid'], automargin=True),
        yaxis=dict(title=y_title, gridcolor=colors['grid'], zerolinecolor=colors['grid'], automargin=True),
    )
    return figure, colors


def _curve_trace(points, shift_c, name, color, dash='solid'):
    return go.Scatter(
        x=[q for q, _ in points], y=[t + shift_c for _, t in points],
        name=name, mode='lines+markers', line=dict(color=color, width=3, dash=dash),
        marker=dict(size=5),
        hovertemplate='%{y:.2f} °C<br>Тепловая нагрузка %{x:.2f} кВт<extra>%{fullData.name}</extra>',
    )


def composite_chart(analysis, shifted=False, printable=False):
    ordinate = 'Сдвинутая температура, °C' if shifted else 'Температура, °C'
    figure, colors = _figure(printable, 'Тепловая нагрузка, кВт', ordinate)
    half = 0 if shifted else analysis.dt_min / 2
    if analysis.hot_curve:
        figure.add_trace(_curve_trace(analysis.hot_curve, half, 'Горячая кривая · хладагент', colors['hot']))
    if analysis.cold_curve:
        figure.add_trace(_curve_trace(analysis.cold_curve, -half, 'Холодная кривая · воздух', colors['air'], 'dash'))
    if analysis.recovered_kw > EPS:
        start = analysis.cold_utility_kw
        end = start + analysis.recovered_kw
        figure.add_vrect(
            x0=start, x1=end, fillcolor=colors['water'], opacity=0.1, layer='below', line_width=0,
        )
    if shifted:
        hot_events = _x_range_by_temperature(analysis.hot_curve)
        cold_events = _x_range_by_temperature(analysis.cold_curve)
        for level in analysis.pinch_temperatures_c:
            hot_range = _positions_at_temperature(hot_events, level)
            cold_range = _positions_at_temperature(cold_events, level)
            if hot_range and cold_range:
                x = max(hot_range[0], cold_range[0])
                if x <= min(hot_range[1], cold_range[1]) + EPS:
                    figure.add_trace(go.Scatter(
                        x=[x], y=[level], mode='markers', marker=dict(color=colors['accent'], size=11, symbol='diamond'),
                        name='Пинч', showlegend=False, hovertemplate='Пинч %{y:.2f} °C<extra></extra>',
                    ))
    return figure


def _x_range_by_temperature(curve):
    groups = {}
    for q, t_c in curve:
        groups.setdefault(t_c, []).append(q)
    return groups


def _positions_at_temperature(groups, t_c):
    if t_c in groups:
        return (min(groups[t_c]), max(groups[t_c]))
    temperatures = sorted(groups)
    for low, high in zip(temperatures, temperatures[1:]):
        if low < t_c < high:
            q_start, q_end = max(groups[low]), min(groups[high])
            q = q_start + (q_end - q_start) * (t_c - low) / (high - low)
            return (q, q)
    return None


def cascade_chart(analysis, printable=False):
    figure, colors = _figure(printable, 'Остаток теплового каскада, кВт', 'Сдвинутая температура, °C')
    if analysis.steps:
        x = [analysis.hot_utility_kw, *(step.residual_kw for step in analysis.steps)]
        y = [analysis.steps[0].upper_c, *(step.lower_c for step in analysis.steps)]
        figure.add_trace(go.Scatter(
            x=x, y=y, mode='lines+markers', name='Скорректированный каскад',
            line=dict(color=colors['water'], width=3), marker=dict(size=6),
            hovertemplate='%{y:.2f} °C<br>Остаток %{x:.2f} кВт<extra></extra>',
        ))
    return figure


def local_chart(result, printable=False):
    figure, colors = _figure(printable, 'Переданная теплота от горячего конца, кВт', 'Температура, °C')
    points = result.recovery_profile
    if not points:
        figure.add_annotation(text='У этого режима нет передачи теплоты', xref='paper', yref='paper',
                              x=0.5, y=0.5, showarrow=False)
        return figure
    for attribute, name, color, dash in (
        ('hot_c', 'Хладагент', colors['hot'], 'solid'),
        ('water_c', 'Теплоноситель', colors['water'], 'dash'),
    ):
        figure.add_trace(go.Scatter(
            x=[p.q_kw for p in points], y=[getattr(p, attribute) for p in points],
            text=[p.label for p in points], name=name, mode='lines+markers',
            line=dict(color=color, width=3, dash=dash), marker=dict(size=6),
            hovertemplate='%{text}<br>%{y:.2f} °C<br>%{x:.2f} кВт<extra>%{fullData.name}</extra>',
        ))
    minimum = min(points, key=lambda p: p.hot_c - p.water_c)
    figure.add_trace(go.Scatter(
        x=[minimum.q_kw, minimum.q_kw], y=[minimum.water_c, minimum.hot_c],
        mode='lines+markers', marker=dict(size=6), line=dict(color=colors['accent'], dash='dot', width=2),
        name=f'Мин. напор {minimum.hot_c - minimum.water_c:.2f} К', hoverinfo='skip',
    ))
    return figure


def coil_chart(result, coil_name, printable=False):
    figure, colors = _figure(printable, 'Переданная теплота от горячего конца, кВт', 'Температура, °C')
    coil = next((c for c in result.coils if c.name == coil_name), None)
    if coil is None or coil.duty_kw <= EPS:
        return figure
    for values, name, color, dash in (
        ([result.supply_c, result.return_c], 'Теплоноситель', colors['water'], 'solid'),
        ([coil.outlet_c, coil.inlet_c], 'Воздух', colors['air'], 'dash'),
    ):
        figure.add_trace(go.Scatter(
            x=[0, coil.duty_kw], y=values, name=name, mode='lines+markers',
            line=dict(color=color, width=3, dash=dash),
            hovertemplate='%{y:.2f} °C<br>%{x:.2f} кВт<extra>%{fullData.name}</extra>',
        ))
    return figure


def _label(figure, x, y, text, color, *, anchor='left', size=12, yshift=0):
    figure.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor=anchor, yshift=yshift,
                          font=dict(color=color, size=size))


def _line(figure, x0, y0, x1, y1, color, *, width=2, dash='solid'):
    figure.add_shape(type='line', x0=x0, y0=y0, x1=x1, y1=y1,
                     line=dict(color=color, width=width, dash=dash))


def _arrow(figure, x0, y, x1, color):
    figure.add_annotation(x=x1, y=y, ax=x0, ay=y, xref='x', yref='y', axref='x', ayref='y',
                          text='', showarrow=True, arrowhead=2, arrowsize=1.3, arrowwidth=2,
                          arrowcolor=color)


def _temperature(value):
    return f'{value:.2f} °C' if value is not None and isfinite(value) else '—'


def network_chart(zones, result, printable=False):
    """Show actual modeled duties across exchanger matches and air branches."""
    figure, colors = _figure(printable, height=max(455, 315 + 65 * len(result.coils)))
    hot, water, air = colors['hot'], colors['water'], colors['air']
    hot_y, supply_y, return_y = 3.65, 2.85, 2.25
    top_left, right_end, exchanger = 0.4, 10.6, 2.65
    hot_zones = tuple(zones)
    profile = result.recovery_profile
    discharge = hot_zones[0].t_in_c if hot_zones else None
    to_main = profile[-1].hot_c if profile else discharge
    supply = result.supply_c
    return_temp = result.return_c

    figure.update_layout(
        xaxis=dict(visible=False, range=[0, 11.1], fixedrange=True),
        yaxis=dict(visible=False, range=[1.42 - 0.66 * max(0, len(result.coils) - 1) - 0.45, 4.25], fixedrange=True),
        margin=dict(l=22, r=22, t=12, b=20), showlegend=False,
    )
    _line(figure, top_left, hot_y, right_end, hot_y, hot, width=3)
    _arrow(figure, right_end - 0.48, hot_y, right_end, hot)
    _label(figure, top_left, hot_y, f'<b>Хладагент</b> · {_temperature(discharge)}', hot, yshift=16)
    _label(figure, right_end, hot_y,
           f'В штатный конденсатор · {result.reject_kw:.2f} кВт · {_temperature(to_main)}', hot,
           anchor='right', yshift=16)

    _line(figure, exchanger, hot_y, exchanger, return_y, water, width=2)
    _line(figure, exchanger, supply_y, right_end, supply_y, water, width=3)
    _line(figure, exchanger, return_y, right_end, return_y, water, width=2, dash='dot')
    _arrow(figure, right_end - 0.46, supply_y, right_end, water)
    _arrow(figure, exchanger + 0.46, return_y, exchanger, water)
    _label(figure, top_left, supply_y + 0.25, f'<b>Утилизатор</b> · {result.recovered_kw:.2f} кВт', colors['ink'])
    _label(figure, top_left, supply_y, f'Подача {_temperature(supply)}', water)
    _label(figure, top_left, return_y, f'Обратка {_temperature(return_temp)}', water)
    figure.add_trace(go.Scatter(
        x=[exchanger], y=[hot_y], mode='markers', marker=dict(size=12, symbol='diamond', color=hot),
        hovertemplate=f'Утилизатор {result.recovered_kw:.2f} кВт<extra></extra>',
    ))

    for index, coil in enumerate(result.coils):
        level = 1.42 - 0.66 * index
        x = 4.1 + (5.0 * index / max(1, len(result.coils) - 1))
        active = coil.duty_kw > EPS
        branch_color = air if active else colors['muted']
        if active:
            _line(figure, x - 0.13, supply_y, x - 0.13, level, water, width=1.5)
            _line(figure, x + 0.13, return_y, x + 0.13, level, water, width=1.5, dash='dot')
        _line(figure, top_left, level, right_end, level, branch_color, width=2)
        _arrow(figure, right_end - 0.42, level, right_end, branch_color)
        name = escape(coil.name)
        _label(figure, top_left, level, f'<b>{name}</b> · {_temperature(coil.inlet_c)}', branch_color, yshift=15)
        label = f'{_temperature(coil.outlet_c)} · {coil.duty_kw:.2f} кВт'
        if coil.backup_kw > EPS:
            label += f' · догрев {coil.backup_kw:.2f} кВт'
        _label(figure, right_end, level, label, branch_color, anchor='right', yshift=15)
        figure.add_trace(go.Scatter(
            x=[x], y=[level], mode='markers', marker=dict(size=10, symbol='diamond', color=branch_color),
            hovertemplate=f'{name} · калорифер {coil.duty_kw:.2f} кВт<extra></extra>',
        ))
    return figure


def ph_chart(cycle, saturation=None, printable=False):
    figure, colors = _figure(printable, 'Удельная энтальпия, кДж/кг', 'Абсолютное давление, кПа')
    figure.update_yaxes(type='log')
    states = cycle.states
    blend = cycle.inputs.fluid in BLENDS
    boundary_names = ('Линия кипения · жидкость', 'Линия росы · пар')
    for i, branch in enumerate(saturation or ()):
        name = boundary_names[i] if blend else 'Линия насыщения'
        figure.add_trace(go.Scatter(
            x=[item[0] for item in branch], y=[item[1] for item in branch], name=name,
            mode='lines', line=dict(color=colors['muted'], width=1.8, dash='dash' if i == 1 and blend else 'solid'),
            showlegend=blend or i == 0,
            hovertemplate='%{x:.2f} кДж/кг<br>%{y:.2f} кПа<extra>%{fullData.name}</extra>',
        ))
    keys = ('1', '1e', '1′', '2', '2″', '3', '3′', '4')
    points = [states[key] for key in keys if key in states]
    unique = []
    for point in points:
        if not unique or (abs(point.h_kj_kg - unique[-1].h_kj_kg) > EPS or
                          abs(point.p_kpa - unique[-1].p_kpa) > EPS):
            unique.append(point)
    if unique:
        outline = [*unique, unique[0]]
        h_values = [point.h_kj_kg for point in unique]
        p_values = [point.p_kpa for point in unique]
        h_span = max(20.0, max(h_values) - min(h_values))
        p_dome_max = max((p for branch in saturation or () for _, p in branch), default=0.0)
        figure.update_xaxes(range=[min(h_values) - 0.5 * h_span, max(h_values) + 0.12 * h_span])
        p_low, p_high = min(p_values) / 2.8, 1.13 * max(p_dome_max, max(p_values))
        log_low, log_high = log10(p_low), log10(p_high)
        ticks = [multiple * 10.0**power for power in range(int(log_low // 1), int(log_high // 1) + 1)
                 for multiple in (1, 2, 5) if p_low <= multiple * 10.0**power <= p_high]
        figure.update_yaxes(range=[log_low, log_high], tickmode='array', tickvals=ticks,
                            ticktext=[f'{p:,.0f}'.replace(',', ' ') if p >= 1 else f'{p:g}' for p in ticks])
        figure.add_trace(go.Scatter(
            x=[s.h_kj_kg for s in outline], y=[s.p_kpa for s in outline], mode='lines',
            line=dict(color=colors['hot'], width=3), name='Холодильный цикл', hoverinfo='skip',
        ))
        positions = {'1': 'bottom right', '1e': 'bottom center', '1′': 'middle right',
                     '2': 'top right', '2″': 'top left', '3': 'top right', '3′': 'top left', '4': 'bottom left'}
        figure.add_trace(go.Scatter(
            x=[s.h_kj_kg for s in unique], y=[s.p_kpa for s in unique], text=[s.label for s in unique],
            textposition=[positions.get(s.label, 'top center') for s in unique], mode='markers+text',
            marker=dict(size=7, color=colors['hot']), textfont=dict(color=colors['ink']),
            customdata=[[s.description, s.t_c] for s in unique],
            hovertemplate='%{text} · %{customdata[0]}<br>%{customdata[1]:.2f} °C<br>%{x:.2f} кДж/кг<br>%{y:.2f} кПа<extra></extra>',
            showlegend=False,
        ))
    if '1′' in states and '2s' in states:
        suction, isentropic = states['1′'], states['2s']
        figure.add_trace(go.Scatter(
            x=[suction.h_kj_kg, isentropic.h_kj_kg], y=[suction.p_kpa, isentropic.p_kpa],
            text=['', isentropic.label], textposition='top left', mode='lines+markers+text',
            marker=dict(color=colors['accent'], size=[0, 6]), line=dict(color=colors['accent'], dash='dot', width=1.5),
            name='Изоэнтропная опорная точка', hovertemplate='%{text}<br>%{x:.2f} кДж/кг<br>%{y:.2f} кПа<extra></extra>',
        ))
    return figure


def feasibility_chart(profile, units, result, water_delta_k, min_approach_k=5.0, printable=False):
    """Plot the lower and upper supply-temperature boundaries by trial duty."""
    from thermal import supply_bounds

    figure, colors = _figure(printable, 'Утилизируемая мощность, кВт', 'Температура подачи, °C')
    if not profile:
        return figure
    maximum = min(result.demand_kw, profile[-1].q_kw)
    if maximum <= EPS or water_delta_k <= 0:
        figure.add_annotation(text='Для построения области нужна положительная нагрузка',
                              xref='paper', yref='paper', x=0.5, y=0.5, showarrow=False)
        return figure
    samples = sorted({
        *(maximum * (i / 100) for i in range(1, 101)), maximum / 10_000,
        *(p.q_kw for p in profile if EPS < p.q_kw < maximum),
        *(q for q in (result.recovered_kw,) if EPS < q < maximum),
    })
    bounds = [supply_bounds(profile, units, q, water_delta_k, min_approach_k) for q in samples]
    lows = [low if isfinite(low) else None for low, _ in bounds]
    highs = [high if isfinite(high) else None for _, high in bounds]
    valid_x = [q for q, (low, high) in zip(samples, bounds) if isfinite(low) and isfinite(high) and low <= high + EPS]
    if len(valid_x) > 1:
        valid_bounds = [supply_bounds(profile, units, q, water_delta_k, min_approach_k) for q in valid_x]
        figure.add_trace(go.Scatter(
            x=[*valid_x, *valid_x[::-1]],
            y=[*(item[0] for item in valid_bounds), *(item[1] for item in valid_bounds[::-1])],
            fill='toself', mode='none', fillcolor='rgba(57,217,188,0.16)',
            name='Допустимая область', hoverinfo='skip',
        ))
    for limits, color, name, dash in (
        (lows, colors['air'], 'Нижняя · калориферы', 'dash'),
        (highs, colors['hot'], 'Верхняя · утилизатор', 'solid'),
    ):
        figure.add_trace(go.Scatter(
            x=samples, y=limits, name=name, mode='lines', line=dict(color=color, width=2.6, dash=dash),
            hovertemplate='%{x:.2f} кВт<br>%{y:.2f} °C<extra>%{fullData.name}</extra>',
        ))
    if result.recovered_kw > EPS and result.supply_c is not None:
        figure.add_trace(go.Scatter(
            x=[result.recovered_kw], y=[result.supply_c], mode='markers', name='Расчётная точка',
            marker=dict(symbol='diamond', size=12, color=colors['accent']),
            hovertemplate='%{x:.2f} кВт<br>Подача %{y:.2f} °C<extra></extra>',
        ))
    return figure
