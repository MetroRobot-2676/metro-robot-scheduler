"""MetroRobot：单线地铁无人小车协同调度可视化平台。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from scheduler import (
    Config, MetroProblem, format_clock, optimize, validate_schedule,
)
from visualization import (
    build_comparison_figure, build_convergence_figure, build_replay_figure,
    build_space_time_figure, build_vehicle_figure,
)


st.set_page_config(
    page_title="MetroRobot · 地铁无人小车协同调度",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
    --bg: #070b16;
    --panel: rgba(15, 23, 42, 0.74);
    --line: rgba(100, 116, 139, 0.24);
    --text: #e5eefb;
    --muted: #8294b3;
    --cyan: #22d3ee;
    --violet: #a78bfa;
    --green: #34d399;
    --red: #fb7185;
}
.stApp {
    color: var(--text);
    background:
        radial-gradient(circle at 8% -10%, rgba(34, 211, 238, 0.12), transparent 32%),
        radial-gradient(circle at 92% 4%, rgba(139, 92, 246, 0.13), transparent 31%),
        linear-gradient(155deg, #070b16 0%, #0a1020 52%, #080d19 100%);
}
[data-testid="stHeader"] {background: rgba(7, 11, 22, 0.35);}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(11, 18, 34, 0.98), rgba(8, 13, 26, 0.98));
    border-right: 1px solid rgba(34, 211, 238, 0.14);
}
[data-testid="stSidebar"] .block-container {padding-top: 1.4rem;}
.block-container {max-width: 1640px; padding: 1.4rem 2.2rem 3rem;}
.hero {
    position: relative;
    overflow: hidden;
    padding: 1.65rem 1.9rem 1.55rem;
    margin-bottom: 1.15rem;
    border: 1px solid rgba(34, 211, 238, 0.20);
    border-radius: 20px;
    background:
        linear-gradient(110deg, rgba(14, 28, 49, 0.94), rgba(18, 18, 46, 0.84)),
        repeating-linear-gradient(90deg, transparent 0, transparent 39px, rgba(34,211,238,.05) 40px);
    box-shadow: 0 20px 55px rgba(0, 0, 0, 0.22), inset 0 1px 0 rgba(255,255,255,.04);
}
.hero::after {
    content: "";
    position: absolute;
    width: 330px;
    height: 330px;
    right: -95px;
    top: -180px;
    border: 1px solid rgba(167, 139, 250, 0.20);
    border-radius: 50%;
    box-shadow: 0 0 0 45px rgba(167,139,250,.025), 0 0 0 90px rgba(34,211,238,.018);
}
.kicker {
    color: #67e8f9;
    font-size: .73rem;
    font-weight: 700;
    letter-spacing: .22em;
    margin-bottom: .55rem;
}
.hero h1 {
    font-size: clamp(1.65rem, 2.8vw, 2.55rem);
    line-height: 1.18;
    font-weight: 750;
    letter-spacing: .02em;
    margin: 0 0 .55rem;
    color: #f1f7ff;
}
.hero p {color: #91a5c3; font-size: .94rem; margin: 0; max-width: 860px; line-height: 1.65;}
.chips {display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem;}
.chip {
    padding: .3rem .7rem;
    border-radius: 999px;
    border: 1px solid rgba(103, 232, 249, 0.20);
    background: rgba(34, 211, 238, 0.06);
    color: #a5b9d6;
    font-size: .74rem;
}
.side-brand {padding: .15rem 0 1rem; border-bottom: 1px solid var(--line); margin-bottom: .8rem;}
.side-brand strong {font-size: 1.18rem; letter-spacing: .04em; color: #e0f2fe;}
.side-brand span {display: block; color: var(--muted); font-size: .73rem; margin-top: .25rem; letter-spacing: .12em;}
.section-title {display: flex; align-items: baseline; gap: .7rem; margin: .6rem 0 .75rem;}
.section-title strong {font-size: 1.12rem; color: #edf6ff; letter-spacing: .02em;}
.section-title span {font-size: .75rem; color: var(--muted);}
.metric-card {
    min-height: 126px;
    padding: 1rem 1.05rem .9rem;
    border-radius: 15px;
    border: 1px solid var(--line);
    background: linear-gradient(145deg, rgba(19, 29, 51, .91), rgba(12, 20, 37, .85));
    box-shadow: inset 0 1px 0 rgba(255,255,255,.025);
    position: relative;
    overflow: hidden;
}
.metric-card::before {content: ""; position: absolute; left: 0; top: 17px; bottom: 17px; width: 2px; background: var(--accent); box-shadow: 0 0 14px var(--accent);}
.metric-label {font-size: .78rem; color: var(--muted); margin-bottom: .55rem;}
.metric-value {font-size: 1.7rem; line-height: 1.1; font-weight: 720; color: #f1f7ff; font-variant-numeric: tabular-nums;}
.metric-value small {font-size: .72rem; color: #8294b3; font-weight: 400; margin-left: .25rem;}
.metric-delta {font-size: .71rem; color: var(--accent); margin-top: .55rem;}
.panel-note {
    padding: .7rem .9rem;
    border: 1px solid rgba(100,116,139,.18);
    background: rgba(15,23,42,.38);
    border-radius: 10px;
    color: #8ea2c0;
    font-size: .78rem;
    line-height: 1.6;
    margin: .2rem 0 1rem;
}
.stTabs [data-baseweb="tab-list"] {gap: .5rem; border-bottom: 1px solid var(--line);}
.stTabs [data-baseweb="tab"] {
    height: 44px;
    padding: 0 1.1rem;
    border-radius: 9px 9px 0 0;
    color: #8ea2c0;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    color: #67e8f9 !important;
    background: rgba(34,211,238,.065) !important;
    border-bottom: 2px solid #22d3ee !important;
}
.stButton > button {
    width: 100%;
    border: 1px solid rgba(103,232,249,.42);
    border-radius: 11px;
    color: #06121c;
    background: linear-gradient(100deg, #67e8f9, #22d3ee 55%, #818cf8);
    font-weight: 700;
    padding: .65rem 1rem;
    box-shadow: 0 7px 24px rgba(34,211,238,.15);
}
.stButton > button:hover {filter: brightness(1.08); border-color: #a5f3fc; color: #020617;}
.stDownloadButton > button {
    width: 100%;
    background: rgba(34,211,238,.065);
    color: #a5f3fc;
    border: 1px solid rgba(34,211,238,.22);
    border-radius: 9px;
}
[data-testid="stDataFrame"] {border: 1px solid rgba(100,116,139,.20); border-radius: 12px; overflow: hidden;}
[data-testid="stMetric"] {background: rgba(15,23,42,.5); border: 1px solid var(--line); border-radius: 12px; padding: .8rem;}
[data-testid="stAlert"] {border-radius: 11px;}
.js-plotly-plot .plotly .modebar {background: rgba(15,23,42,.6) !important; border-radius: 8px;}
hr {border-color: var(--line) !important;}
.footer {margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--line); color: #62748f; font-size: .72rem; display: flex; justify-content: space-between; gap: 1rem;}
.model-card {padding: 1rem 1.1rem; border: 1px solid var(--line); border-radius: 13px; background: rgba(15,23,42,.52); color: #9aacc7; line-height: 1.7; min-height: 180px;}
.model-card strong {color: #dbeafe;}
@media (max-width: 900px) {
    .block-container {padding: 1rem;}
    .hero {padding: 1.25rem;}
    .metric-card {min-height: 108px; margin-bottom: .5rem;}
    .metric-value {font-size: 1.4rem;}
}
</style>
""", unsafe_allow_html=True)


def metric_card(label: str, value: str, unit: str, delta: str, color: str) -> None:
    st.markdown(f"""
    <div class="metric-card" style="--accent:{color}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}<small>{unit}</small></div>
        <div class="metric-delta">{delta}</div>
    </div>
    """, unsafe_allow_html=True)


def section_title(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="section-title"><strong>{title}</strong><span>{subtitle}</span></div>',
        unsafe_allow_html=True,
    )


def trip_dataframe(schedule) -> pd.DataFrame:
    return pd.DataFrame([{
        "小车": f"V{item.vehicle + 1}",
        "趟次": item.trip + 1,
        "执行路线": item.route_names,
        "装载/件": item.packages,
        "出发": format_clock(item.start),
        "返回": format_clock(item.end),
        "趟次时长/min": round(item.end - item.start, 1),
        "乘坐班次": item.train_ids,
        "迟到/min": round(item.late_minutes, 1),
    } for item in sorted(schedule.trips, key=lambda row: (row.vehicle, row.trip))])


def delivery_dataframe(schedule) -> pd.DataFrame:
    return pd.DataFrame([{
        "小车": f"V{item.vehicle + 1}",
        "趟次": item.trip + 1,
        "站点": item.station_name,
        "包裹/件": item.demand,
        "到站班次": item.train_id,
        "到达": format_clock(item.arrival),
        "期望时间窗": f"{format_clock(item.window_open)}–{format_clock(item.window_close)}",
        "开始服务": format_clock(item.service_start),
        "完成服务": format_clock(item.service_end),
        "迟到/min": round(item.late_minutes, 1),
    } for item in sorted(schedule.deliveries, key=lambda row: row.service_start)])


def station_dataframe(problem: MetroProblem) -> pd.DataFrame:
    return pd.DataFrame([{
        "编号": station.station_id,
        "站点": station.name,
        "距仓库/km": station.distance_km,
        "包裹需求/件": station.demand,
        "站内服务/min": station.service_minutes,
        "期望时间窗": "全天" if station.station_id == 0 else (
            f"{format_clock(station.window_open)}–{format_clock(station.window_close)}"
        ),
    } for station in problem.stations])


with st.sidebar:
    st.markdown("""
    <div class="side-brand">
        <strong>METROROBOT</strong>
        <span>DISPATCH CONTROL CENTER</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("##### 调度参数")
    vehicle_count = st.slider("无人小车数量", 2, 4, 3, help="同时参与配送的小车数量")
    vehicle_capacity = st.slider("单车格子容量", 4, 10, 5, help="每趟最多可装载的包裹数")
    headway = st.slider("列车发车间隔 / 分钟", 5, 10, 6)
    penalty = st.slider("超时惩罚系数", 0.0, 5.0, 1.0, 0.2,
                        help="数值越大，算法越偏向减少迟到")
    st.markdown("##### 算法与回放")
    iterations = st.select_slider(
        "优化迭代强度", options=[800, 1500, 2500, 4000, 6000], value=2500,
    )
    seed = st.number_input("数据随机种子", min_value=0, max_value=9999, value=42, step=1)
    show_trains = st.checkbox("显示背景列车时刻线", value=True)
    frame_step = st.select_slider("回放时间步长 / 分钟", options=[1, 2, 3, 5], value=2)
    speed_label = st.select_slider("回放速度", options=["慢速", "标准", "快速"], value="标准")
    speed_ms = {"慢速": 300, "标准": 150, "快速": 65}[speed_label]
    run_clicked = st.button("运行智能调度", type="primary")
    st.caption("修改参数后，点击运行生成新方案。")

signature = (
    int(vehicle_count), int(vehicle_capacity), int(headway), float(penalty),
    int(iterations), int(seed),
)
if "dispatch_result" not in st.session_state or run_clicked:
    config = Config(
        vehicle_count=int(vehicle_count),
        vehicle_capacity=int(vehicle_capacity),
        headway_minutes=int(headway),
        penalty_weight=float(penalty),
        seed=int(seed),
        iterations=int(iterations),
    )
    with st.spinner("正在匹配列车班次并搜索更优调度方案……"):
        problem = MetroProblem(config)
        baseline, optimized, history = optimize(problem)
        errors = validate_schedule(optimized, problem)
    st.session_state.dispatch_result = {
        "signature": signature,
        "config": config,
        "problem": problem,
        "baseline": baseline,
        "optimized": optimized,
        "history": history,
        "errors": errors,
    }

result = st.session_state.dispatch_result
config = result["config"]
problem = result["problem"]
baseline = result["baseline"]
optimized = result["optimized"]
history = result["history"]
errors = result["errors"]

with st.sidebar:
    st.divider()
    if result["signature"] != signature:
        st.warning("参数已修改，当前仍展示上一次运行结果。")
    if errors:
        st.error("；".join(errors))
    else:
        st.success("容量、站点覆盖与时间线校验通过")
    st.caption(
        f"当前结果：V{config.vehicle_count} · 容量 {config.vehicle_capacity} · "
        f"间隔 {config.headway_minutes} min · 种子 {config.seed}"
    )

improvement = (baseline.objective - optimized.objective) / baseline.objective * 100 if baseline.objective else 0.0
st.markdown(f"""
<div class="hero">
    <div class="kicker">METRO-ROBOT COLLABORATIVE SCHEDULING</div>
    <h1>单线地铁无人小车协同调度平台</h1>
    <p>以固定地铁时刻表为运输骨干，联合优化小车分工、多趟次补货与站点访问顺序，在总完成时间和配送准时性之间寻找平衡。</p>
    <div class="chips">
        <span class="chip">{len(problem.stations)} 座车站</span>
        <span class="chip">{sum(s.demand for s in problem.stations)} 件包裹</span>
        <span class="chip">{config.vehicle_count} 台无人小车</span>
        <span class="chip">多趟次容量约束</span>
        <span class="chip">固定班次 · 软时间窗</span>
        <span class="chip">综合目标优化 {improvement:.1f}%</span>
    </div>
</div>
""", unsafe_allow_html=True)

columns = st.columns(5)
with columns[0]:
    delta = (optimized.makespan - baseline.makespan) / baseline.makespan * 100
    metric_card("全部配送完成", f"{optimized.makespan:.1f}", "min", f"较基准 {delta:+.1f}%", "#22d3ee")
with columns[1]:
    metric_card("综合目标值", f"{optimized.objective:.1f}", "", f"较基准降低 {improvement:.1f}%", "#a78bfa")
with columns[2]:
    metric_card("执行总趟次", f"{optimized.total_trips}", "趟", f"基准方案 {baseline.total_trips} 趟", "#818cf8")
with columns[3]:
    late_delta = optimized.total_lateness - baseline.total_lateness
    metric_card("总迟到时间", f"{optimized.total_lateness:.1f}", "min", f"较基准 {late_delta:+.1f} min", "#fb7185")
with columns[4]:
    metric_card("累计等待时间", f"{optimized.total_wait:.1f}", "min", f"乘车累计 {optimized.total_ride:.1f} min", "#fbbf24")

st.write("")
tab_overview, tab_replay, tab_tasks, tab_model = st.tabs([
    "调度总览", "线路动态回放", "趟次与配送明细", "数据与模型",
])

with tab_overview:
    section_title("线路—时间协同图", "列车斜线为固定班次，小车轨迹由算法逐段解码")
    view_name = st.radio(
        "选择时间线方案", ["智能优化方案", "顺序装载基准"],
        horizontal=True, label_visibility="collapsed",
    )
    displayed = optimized if view_name == "智能优化方案" else baseline
    st.plotly_chart(
        build_space_time_figure(problem, displayed, show_trains),
        use_container_width=True,
        config={"displaylogo": False, "scrollZoom": False},
    )
    st.markdown("""
    <div class="panel-note">读图说明：彩色实线为乘车，细虚线为等列车，黄色虚线为等取件时间窗，粗横线为站内配送；红色表示迟到。背景浅绿色横带为各站期望时间窗。</div>
    """, unsafe_allow_html=True)

    section_title("优化前后对比", "相同需求、相同列车时刻表下的可复现实验")
    comparison_rows = []
    for label, attribute, unit in [
        ("总完成时间", "makespan", "min"),
        ("总趟次", "total_trips", "趟"),
        ("总迟到时间", "total_lateness", "min"),
        ("累计等待时间", "total_wait", "min"),
        ("综合目标值", "objective", ""),
    ]:
        before = getattr(baseline, attribute)
        after = getattr(optimized, attribute)
        change = ((after - before) / before * 100) if before else (0.0 if after == 0 else float("inf"))
        comparison_rows.append({
            "指标": label,
            "顺序装载基准": f"{before:.1f} {unit}".strip(),
            "智能优化方案": f"{after:.1f} {unit}".strip(),
            "变化": "—" if not before and after else f"{change:+.1f}%",
        })
    st.dataframe(
        pd.DataFrame(comparison_rows), hide_index=True,
        use_container_width=True, height=228,
    )
    st.plotly_chart(
        build_comparison_figure(baseline, optimized), use_container_width=True,
        config={"displayModeBar": False},
    )

    left, right = st.columns(2)
    with left:
        section_title("算法收敛过程", "多起点模拟退火记录的历史最优值")
        st.plotly_chart(build_convergence_figure(history), use_container_width=True,
                        config={"displayModeBar": False})
    with right:
        section_title("小车时间构成", "比较各车乘车、服务与等待时间")
        st.plotly_chart(build_vehicle_figure(optimized), use_container_width=True,
                        config={"displayModeBar": False})

with tab_replay:
    section_title("全线运行回放", "点击播放或暂停，也可拖动底部时间轴查看任意时刻")
    st.plotly_chart(
        build_replay_figure(problem, optimized, frame_step=frame_step, speed_ms=speed_ms),
        use_container_width=True, config={"displayModeBar": False},
    )
    st.markdown("""
    <div class="panel-note">方块 V1–V4 表示无人小车；位置在站间连续插值，悬停可查看乘车、配送、等待或补货状态。站点变为绿色表示该站配送服务已完成。</div>
    """, unsafe_allow_html=True)
    section_title("各车任务概览", "完成时间以最后一次返回中心仓库为准")
    vehicle_summary = []
    for vehicle, completion in enumerate(optimized.vehicle_completion):
        trips = [trip for trip in optimized.trips if trip.vehicle == vehicle]
        deliveries = [item for item in optimized.deliveries if item.vehicle == vehicle]
        vehicle_summary.append({
            "小车": f"V{vehicle + 1}",
            "执行趟次": len(trips),
            "服务站点": len(deliveries),
            "运输包裹/件": sum(item.demand for item in deliveries),
            "完成时刻": format_clock(completion),
            "总耗时/min": round(completion, 1),
        })
    st.dataframe(pd.DataFrame(vehicle_summary), hide_index=True, use_container_width=True)

with tab_tasks:
    section_title("多趟次任务计划", "每一行对应一次从仓库出发并最终返回仓库的完整任务")
    trip_df = trip_dataframe(optimized)
    vehicle_options = trip_df["小车"].unique().tolist()
    selected_vehicles = st.multiselect("按小车筛选", vehicle_options, default=vehicle_options)
    filtered_trips = trip_df[trip_df["小车"].isin(selected_vehicles)]
    st.dataframe(filtered_trips, hide_index=True, use_container_width=True, height=300)
    st.download_button(
        "下载趟次计划 CSV", filtered_trips.to_csv(index=False).encode("utf-8-sig"),
        file_name="metro_robot_trips.csv", mime="text/csv",
    )

    section_title("逐站配送记录", "到达时间、软时间窗、服务完成时间与迟到量均可追溯")
    delivery_df = delivery_dataframe(optimized)
    filtered_deliveries = delivery_df[delivery_df["小车"].isin(selected_vehicles)]

    def highlight_late(row):
        if row["迟到/min"] > 0:
            return ["background-color: rgba(239,68,68,.13); color: #fecdd3"] * len(row)
        return [""] * len(row)

    st.dataframe(
        filtered_deliveries.style.apply(highlight_late, axis=1),
        hide_index=True, use_container_width=True, height=330,
    )
    st.download_button(
        "下载配送记录 CSV", filtered_deliveries.to_csv(index=False).encode("utf-8-sig"),
        file_name="metro_robot_deliveries.csv", mime="text/csv",
    )

with tab_model:
    section_title("合成线路与需求数据", "8 站、22 件包裹；修改随机种子可生成新的实验实例")
    station_df = station_dataframe(problem)
    st.dataframe(station_df, hide_index=True, use_container_width=True)

    left, right = st.columns([1.1, 1])
    with left:
        section_title("目标函数", "总完成时间与迟到惩罚的加权和")
        st.latex(r"\min\; Z = T_{\mathrm{makespan}} + \lambda \sum_{i \in S} L_i")
        st.markdown(f"""
        <div class="model-card">
            当前惩罚系数 <strong>λ = {config.penalty_weight:.1f}</strong>。<br>
            总完成时间是所有小车返回仓库的最晚时刻；迟到量按到站时刻超过期望时间窗上限的分钟数计算。
            提高 λ 后，算法会更愿意增加趟次或调整顺序来减少迟到。
        </div>
        """, unsafe_allow_html=True)
    with right:
        section_title("算法流程", "编码—解码—邻域搜索—保留最优")
        st.markdown("""
        <div class="model-card">
            <strong>1.</strong> 以“小车—趟次—站点序列”完整编码方案。<br>
            <strong>2.</strong> 贪心生成顺序装载与时间窗初始解。<br>
            <strong>3.</strong> 逐站匹配最近可乘地铁班次，自动计入等车、配送与返程。<br>
            <strong>4.</strong> 通过站点交换、迁移、逆序、整趟换车等邻域操作进行模拟退火。<br>
            <strong>5.</strong> 全程保持站点恰好服务一次，且每趟不超载。
        </div>
        """, unsafe_allow_html=True)

    section_title("固定列车时刻表样例", "上下行使用同一列车折返，算法只选择已存在班次")
    timetable_rows = []
    for number in range(6):
        outbound_start = problem.train_departure(0, 1, number)
        inbound_start = problem.train_departure(len(problem.stations) - 1, -1, number)
        timetable_rows.append({
            "列车编号": number + 1,
            "中心仓库上行发车": format_clock(outbound_start),
            "到达东站": format_clock(outbound_start + problem.line_travel_minutes),
            "东站下行发车": format_clock(inbound_start),
            "返回中心仓库": format_clock(inbound_start + problem.line_travel_minutes),
        })
    st.dataframe(pd.DataFrame(timetable_rows), hide_index=True, use_container_width=True)
    st.info("本项目使用自编的合成线路与需求数据，仅用于课程研究和算法演示，不代表真实地铁运营安排。")

st.markdown("""
<div class="footer">
    <span>MetroRobot Scheduler · Streamlit + Plotly + Pandas</span>
    <span>所有指标均由当前调度时间线实时计算</span>
</div>
""", unsafe_allow_html=True)
