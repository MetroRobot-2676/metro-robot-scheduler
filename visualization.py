"""调度平台的 Plotly 图形组件。"""
from __future__ import annotations

import math
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scheduler import MetroProblem, Schedule, format_clock


VEHICLE_COLORS = ["#22d3ee", "#a78bfa", "#fb7185", "#fbbf24"]
BG_COLOR = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.12)"
TEXT_COLOR = "#dbeafe"
MUTED_COLOR = "#8294b3"


def _base_layout(figure: go.Figure, height: int = 500) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(family="Microsoft YaHei, Arial, sans-serif", color=TEXT_COLOR, size=12),
        margin=dict(l=20, r=20, t=52, b=20),
        hoverlabel=dict(
            bgcolor="#111a30", bordercolor="#334155",
            font=dict(family="Microsoft YaHei, Arial", color="#f8fafc"),
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
            font=dict(color=MUTED_COLOR), bgcolor=BG_COLOR,
        ),
    )
    return figure


def build_space_time_figure(
    problem: MetroProblem, schedule: Schedule, show_trains: bool = True,
) -> go.Figure:
    figure = go.Figure()
    last_station = len(problem.stations) - 1
    horizon = schedule.makespan + problem.config.headway_minutes

    if show_trains:
        for direction, name, color in [
            (1, "上行列车", "rgba(125,155,190,0.18)"),
            (-1, "下行列车", "rgba(167,139,250,0.16)"),
        ]:
            x_values: list[float | None] = []
            y_values: list[int | None] = []
            for number in range(100):
                if direction == 1:
                    start = problem.train_departure(0, 1, number)
                    end = start + problem.line_travel_minutes
                    y_pair = [0, last_station]
                else:
                    start = problem.train_departure(last_station, -1, number)
                    end = start + problem.line_travel_minutes
                    y_pair = [last_station, 0]
                if start > horizon:
                    break
                x_values.extend([start, min(end, horizon), None])
                y_values.extend([y_pair[0], y_pair[1], None])
            figure.add_trace(go.Scatter(
                x=x_values, y=y_values, mode="lines", name=name,
                line=dict(color=color, width=1), hoverinfo="skip",
            ))

    # 背景中的浅绿色线段表示各站软时间窗。
    window_x: list[float | None] = []
    window_y: list[int | None] = []
    for station in problem.stations[1:]:
        window_x.extend([station.window_open, station.window_close, None])
        window_y.extend([station.station_id, station.station_id, None])
    figure.add_trace(go.Scatter(
        x=window_x, y=window_y, mode="lines", name="取件时间窗",
        line=dict(color="rgba(52,211,153,0.16)", width=9), hoverinfo="skip",
    ))

    legend_seen: set[str] = set()
    for vehicle in range(problem.config.vehicle_count):
        color = VEHICLE_COLORS[vehicle % len(VEHICLE_COLORS)]
        vehicle_events = [event for event in schedule.events if event.vehicle == vehicle]
        for event in vehicle_events:
            if event.kind == "ride":
                trace_key = f"ride-{vehicle}"
                name = f"小车 V{vehicle + 1}"
                line = dict(color=color, width=4)
                marker = dict(size=5, color=color)
                mode = "lines+markers"
                hover = (
                    f"<b>V{vehicle + 1} · {event.train_id}</b><br>"
                    f"{problem.station_names[event.origin]} → {problem.station_names[event.destination]}<br>"
                    f"{format_clock(event.start)} - {format_clock(event.end)}<br>"
                    f"乘车 {event.end - event.start:.1f} 分钟<extra></extra>"
                )
            elif event.kind == "wait_train":
                trace_key = "wait-train"
                name = "等待列车"
                line = dict(color=color, width=2.5, dash="dot")
                marker = dict(size=4, color=color)
                mode = "lines"
                hover = (
                    f"<b>V{vehicle + 1} · 等待列车</b><br>{problem.station_names[event.station]}<br>"
                    f"等待 {event.end - event.start:.1f} 分钟<extra></extra>"
                )
            elif event.kind == "wait_window":
                trace_key = "wait-window"
                name = "等待时间窗"
                line = dict(color="#fbbf24", width=3, dash="dash")
                marker = dict(size=4, color="#fbbf24")
                mode = "lines"
                hover = (
                    f"<b>V{vehicle + 1} · 等待取件点开放</b><br>{problem.station_names[event.station]}<br>"
                    f"等待 {event.end - event.start:.1f} 分钟<extra></extra>"
                )
            elif event.kind == "service":
                trace_key = "late-service" if event.late_minutes > 1e-9 else "service"
                name = "迟到配送" if event.late_minutes > 1e-9 else "站内配送"
                event_color = "#ef4444" if event.late_minutes > 1e-9 else color
                line = dict(color=event_color, width=9)
                marker = dict(size=5, color=event_color)
                mode = "lines+markers"
                hover = (
                    f"<b>V{vehicle + 1} · {problem.station_names[event.station]}</b><br>"
                    f"交付 {event.packages} 件 · 服务 {event.end - event.start:.1f} 分钟<br>"
                    f"迟到 {event.late_minutes:.1f} 分钟<extra></extra>"
                )
            else:
                trace_key = "reload"
                name = "仓库补货"
                line = dict(color="#94a3b8", width=6)
                marker = dict(size=4, color="#94a3b8")
                mode = "lines"
                hover = "<b>仓库补货</b><br>耗时 1.0 分钟<extra></extra>"

            figure.add_trace(go.Scatter(
                x=[event.start, event.end], y=[event.origin, event.destination],
                mode=mode, name=name, line=line, marker=marker,
                hovertemplate=hover, showlegend=trace_key not in legend_seen,
                legendgroup=trace_key,
            ))
            legend_seen.add(trace_key)

    for delivery in schedule.deliveries:
        late = delivery.late_minutes > 1e-9
        figure.add_trace(go.Scatter(
            x=[delivery.arrival], y=[delivery.station_id], mode="markers",
            marker=dict(
                size=12 if late else 9,
                color="#ef4444" if late else VEHICLE_COLORS[delivery.vehicle % len(VEHICLE_COLORS)],
                symbol="diamond" if late else "circle",
                line=dict(color="#f8fafc", width=1),
            ),
            showlegend=False,
            hovertemplate=(
                f"<b>{delivery.station_name}</b><br>到达 {format_clock(delivery.arrival)}<br>"
                f"时间窗 {format_clock(delivery.window_open)} - {format_clock(delivery.window_close)}<br>"
                f"迟到 {delivery.late_minutes:.1f} 分钟<extra></extra>"
            ),
        ))

    tick_step = 10 if horizon < 220 else 20
    tick_values = list(range(0, int(math.ceil(horizon / tick_step) * tick_step) + 1, tick_step))
    figure.update_xaxes(
        title="运营时间 / 分钟（0 = 08:00）", tickvals=tick_values,
        ticktext=[f"{value}<br>{format_clock(value)}" for value in tick_values],
        range=[0, math.ceil(horizon / tick_step) * tick_step],
        gridcolor=GRID_COLOR, zeroline=False, linecolor=GRID_COLOR,
    )
    figure.update_yaxes(
        tickvals=list(range(len(problem.stations))), ticktext=problem.station_names,
        range=[-0.55, last_station + 0.55], gridcolor=GRID_COLOR,
        zeroline=False, linecolor=GRID_COLOR,
    )
    return _base_layout(figure, 570)


def build_comparison_figure(baseline: Schedule, optimized: Schedule) -> go.Figure:
    metrics = [
        ("总完成时间", "makespan", "分钟"),
        ("总趟次", "total_trips", "趟"),
        ("总迟到", "total_lateness", "分钟"),
        ("综合目标值", "objective", "越低越好"),
    ]
    figure = make_subplots(
        rows=1, cols=4, subplot_titles=[item[0] for item in metrics],
        horizontal_spacing=0.075,
    )
    for index, (_, attribute, unit) in enumerate(metrics, start=1):
        base_value = getattr(baseline, attribute)
        best_value = getattr(optimized, attribute)
        figure.add_trace(go.Bar(
            x=["基准", "优化"], y=[base_value, best_value],
            marker=dict(color=["#475569", "#22d3ee"], cornerradius=6),
            text=[f"{base_value:.1f}", f"{best_value:.1f}"], textposition="outside",
            textfont=dict(color="#dbeafe", size=12), cliponaxis=False,
            hovertemplate=f"%{{x}}：%{{y:.1f}} {unit}<extra></extra>",
            showlegend=False,
        ), row=1, col=index)
        figure.update_yaxes(
            row=1, col=index, gridcolor=GRID_COLOR, zeroline=False,
            range=[0, max(base_value, best_value, 1) * 1.27],
        )
        figure.update_xaxes(row=1, col=index, gridcolor=BG_COLOR)
    figure.update_layout(margin=dict(l=10, r=10, t=62, b=15), bargap=0.52)
    return _base_layout(figure, 320)


def build_convergence_figure(history: list[dict[str, float]]) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=[item["iteration"] for item in history],
        y=[item["objective"] for item in history],
        mode="lines", line=dict(color="#22d3ee", width=3),
        fill="tozeroy", fillcolor="rgba(34,211,238,0.08)",
        name="最优综合目标值", hovertemplate="迭代 %{x}<br>目标值 %{y:.2f}<extra></extra>",
    ))
    figure.update_xaxes(title="迭代次数", gridcolor=GRID_COLOR, zeroline=False)
    figure.update_yaxes(title="目标值", gridcolor=GRID_COLOR, zeroline=False, rangemode="tozero")
    figure.update_layout(showlegend=False, margin=dict(l=15, r=15, t=20, b=15))
    return _base_layout(figure, 310)


def build_vehicle_figure(schedule: Schedule) -> go.Figure:
    figure = go.Figure()
    kinds = [
        ("ride", "乘车", "#22d3ee"),
        ("service", "配送", "#a78bfa"),
        ("wait_train", "等车", "#64748b"),
        ("wait_window", "等时间窗", "#fbbf24"),
    ]
    labels = [f"V{index + 1}" for index in range(len(schedule.vehicle_completion))]
    for kind, name, color in kinds:
        values = []
        for vehicle in range(len(labels)):
            values.append(sum(
                event.end - event.start for event in schedule.events
                if event.vehicle == vehicle and event.kind == kind
            ))
        figure.add_trace(go.Bar(
            y=labels, x=values, name=name, orientation="h",
            marker=dict(color=color), hovertemplate=f"{name}：%{{x:.1f}} 分钟<extra></extra>",
        ))
    figure.update_layout(
        barmode="stack", margin=dict(l=15, r=15, t=45, b=15),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    figure.update_xaxes(title="累计时间 / 分钟", gridcolor=GRID_COLOR, zeroline=False)
    figure.update_yaxes(autorange="reversed", gridcolor=BG_COLOR)
    return _base_layout(figure, 310)


def _robot_state(schedule: Schedule, vehicle: int, time_value: float) -> dict[str, Any]:
    color = VEHICLE_COLORS[vehicle % len(VEHICLE_COLORS)]
    events = [event for event in schedule.events if event.vehicle == vehicle]
    for event in events:
        if event.start - 1e-9 <= time_value < event.end - 1e-9:
            if event.kind == "ride":
                fraction = (time_value - event.start) / max(event.end - event.start, 1e-9)
                position = event.origin + fraction * (event.destination - event.origin)
                status = f"{event.train_id} · {event.origin}站至{event.destination}站"
            else:
                position = float(event.station)
                status_map = {
                    "service": "站内配送", "wait_train": "等待列车",
                    "wait_window": "等待时间窗", "reload": "仓库补货",
                }
                status = status_map.get(event.kind, event.kind)
            return {
                "position": position, "status": status, "packages": event.packages,
                "color": color,
            }
    completed = time_value >= schedule.vehicle_completion[vehicle] - 1e-9
    return {
        "position": 0.0, "status": "已完成并返回仓库" if completed else "仓库待发",
        "packages": 0, "color": color,
    }


def build_replay_figure(
    problem: MetroProblem, schedule: Schedule, frame_step: float = 2.0,
    speed_ms: int = 150,
) -> go.Figure:
    station_count = len(problem.stations)
    vehicle_count = problem.config.vehicle_count
    times = list(range(0, int(schedule.makespan) + 1, int(frame_step)))
    if not times or abs(times[-1] - schedule.makespan) > 1e-9:
        times.append(schedule.makespan)

    def station_trace(time_value: float) -> go.Scatter:
        delivered_ids = {
            delivery.station_id for delivery in schedule.deliveries
            if delivery.service_end <= time_value + 1e-9
        }
        colors = ["#f8fafc"] + [
            "#34d399" if station_id in delivered_ids else "#52617a"
            for station_id in range(1, station_count)
        ]
        sizes = [23] + [15 if station_id in delivered_ids else 12 for station_id in range(1, station_count)]
        return go.Scatter(
            x=list(range(station_count)), y=[0] * station_count, mode="markers",
            marker=dict(color=colors, size=sizes, line=dict(color="#0b1220", width=2)),
            hovertext=[
                f"{station.name}<br>{'已交付' if station.station_id in delivered_ids else '待交付'}"
                for station in problem.stations
            ],
            hoverinfo="text", showlegend=False,
        )

    def robot_trace(time_value: float) -> go.Scatter:
        states = [_robot_state(schedule, vehicle, time_value) for vehicle in range(vehicle_count)]
        return go.Scatter(
            x=[state["position"] for state in states],
            y=[0.26 + vehicle * 0.13 for vehicle in range(vehicle_count)],
            mode="markers+text",
            marker=dict(
                color=[state["color"] for state in states], size=20,
                line=dict(color="#f8fafc", width=1.4), symbol="square",
            ),
            text=[f"V{vehicle + 1}" for vehicle in range(vehicle_count)],
            textposition="top center", textfont=dict(color="#e0f2fe", size=11),
            hovertext=[
                f"V{vehicle + 1} · {state['status']}<br>车上格子：{state['packages']} 件"
                for vehicle, state in enumerate(states)
            ],
            hoverinfo="text", showlegend=False,
        )

    def annotation(time_value: float) -> list[dict[str, Any]]:
        return [dict(
            x=1, y=1.16, xref="paper", yref="paper", showarrow=False,
            text=f"<b>T+{time_value:05.1f} min</b>  ·  {format_clock(time_value)}",
            font=dict(size=15, color="#67e8f9"), align="right",
        )]

    figure = go.Figure(data=[
        go.Scatter(
            x=list(range(station_count)), y=[0] * station_count, mode="lines",
            line=dict(color="#334155", width=10), hoverinfo="skip", showlegend=False,
        ),
        go.Scatter(
            x=list(range(station_count)), y=[-0.23] * station_count,
            mode="text", text=problem.station_names,
            textfont=dict(color="#94a3b8", size=12), hoverinfo="skip", showlegend=False,
        ),
        station_trace(0), robot_trace(0),
    ], frames=[])

    frames = []
    for time_value in times:
        frames.append(go.Frame(
            name=f"{time_value:.1f}",
            data=[station_trace(time_value), robot_trace(time_value)],
            traces=[2, 3], layout=go.Layout(annotations=annotation(time_value)),
        ))
    figure.frames = frames
    figure.update_layout(
        annotations=annotation(0),
        updatemenus=[dict(
            type="buttons", direction="left", x=0, y=1.15,
            pad=dict(l=0, r=0, t=0, b=0), showactive=False,
            bgcolor="#152039", bordercolor="#334155", font=dict(color="#dbeafe"),
            buttons=[
                dict(label="播放", method="animate", args=[None, {
                    "frame": {"duration": speed_ms, "redraw": True},
                    "transition": {"duration": 0}, "fromcurrent": True,
                    "mode": "immediate",
                }]),
                dict(label="暂停", method="animate", args=[[None], {
                    "frame": {"duration": 0, "redraw": False},
                    "transition": {"duration": 0}, "mode": "immediate",
                }]),
            ],
        )],
        sliders=[dict(
            x=0, y=0, len=1.0,
            pad=dict(t=12, b=0), currentvalue=dict(
                prefix="回放时间  ", font=dict(color="#94a3b8"), visible=True,
            ),
            active=0, bgcolor="#1e293b", bordercolor="#334155",
            tickcolor="#64748b", font=dict(color="#94a3b8"),
            steps=[dict(
                label=format_clock(time_value), method="animate",
                args=[[f"{time_value:.1f}"], {
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0}, "mode": "immediate",
                }],
            ) for time_value in times],
        )],
    )
    figure.update_xaxes(range=[-0.55, station_count - 0.45], visible=False)
    figure.update_yaxes(range=[-0.55, 0.9], visible=False)
    figure.update_layout(margin=dict(l=20, r=20, t=75, b=35), showlegend=False)
    return _base_layout(figure, 390)
