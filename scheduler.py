"""单线地铁无人小车多趟次调度模型与模拟退火优化算法。

时间单位统一为分钟，0 表示运营开始（08:00）。算法只使用标准库，
便于独立测试；网页层负责把结果转换为表格和图形。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
import random
from typing import Optional


OPERATION_START_HOUR = 8
BOARDING_BUFFER = 0.15
RELOAD_MINUTES = 1.0
TURNAROUND_MINUTES = 4.0
FIRST_TRAIN_MINUTE = 3.0
TOTAL_PACKAGES = 22


@dataclass(frozen=True)
class Station:
    station_id: int
    name: str
    distance_km: float
    demand: int
    window_open: float
    window_close: float
    service_minutes: float


@dataclass(frozen=True)
class Config:
    vehicle_count: int = 3
    vehicle_capacity: int = 5
    headway_minutes: int = 6
    penalty_weight: float = 1.0
    seed: int = 42
    iterations: int = 2500


@dataclass
class Ride:
    origin: int
    destination: int
    direction: int
    train_number: int
    train_id: str
    departure: float
    arrival: float


@dataclass
class Event:
    vehicle: int
    trip: int
    kind: str
    start: float
    end: float
    station: int
    origin: int
    destination: int
    train_id: str = ""
    late_minutes: float = 0.0
    packages: int = 0
    note: str = ""


@dataclass
class Delivery:
    vehicle: int
    trip: int
    station_id: int
    station_name: str
    demand: int
    arrival: float
    window_open: float
    window_close: float
    service_start: float
    service_end: float
    late_minutes: float
    train_id: str


@dataclass
class Trip:
    vehicle: int
    trip: int
    route: list[int]
    route_names: str
    packages: int
    start: float
    end: float
    train_ids: str
    late_minutes: float


@dataclass
class Schedule:
    routes: list[list[list[int]]]
    events: list[Event] = field(default_factory=list)
    deliveries: list[Delivery] = field(default_factory=list)
    trips: list[Trip] = field(default_factory=list)
    vehicle_completion: list[float] = field(default_factory=list)
    makespan: float = 0.0
    total_lateness: float = 0.0
    total_wait: float = 0.0
    total_ride: float = 0.0
    total_service: float = 0.0
    objective: float = 0.0

    @property
    def total_trips(self) -> int:
        return len(self.trips)

    def metrics(self) -> dict[str, float]:
        return {
            "makespan": round(self.makespan, 2),
            "total_trips": self.total_trips,
            "total_lateness": round(self.total_lateness, 2),
            "objective": round(self.objective, 2),
            "total_wait": round(self.total_wait, 2),
            "total_ride": round(self.total_ride, 2),
        }


class MetroProblem:
    """线路、需求与列车时刻表。"""

    station_names = [
        "中心仓库", "高新园", "大学城", "体育中心",
        "中央公园", "湖滨路", "会展中心", "东站",
    ]
    distances = [0.0, 2.4, 5.3, 8.6, 11.1, 14.8, 18.2, 22.0]

    def __init__(self, config: Config):
        self.config = config
        self.stations = self._generate_stations()
        self.segment_times = self._generate_segment_times()
        self.prefix_times = [0.0]
        for minutes in self.segment_times:
            self.prefix_times.append(self.prefix_times[-1] + minutes)
        self.line_travel_minutes = self.prefix_times[-1]

    def _generate_stations(self) -> list[Station]:
        rng = random.Random(self.config.seed)
        count = len(self.station_names) - 1
        demands = [1] * count
        remaining = TOTAL_PACKAGES - count
        while remaining:
            candidates = [i for i, value in enumerate(demands) if value < 4]
            if not candidates:
                break
            demands[rng.choice(candidates)] += 1
            remaining -= 1

        stations = [Station(0, self.station_names[0], 0.0, 0, 0, 24 * 60, 0)]
        for index in range(1, len(self.station_names)):
            demand = demands[index - 1]
            window_open = float(rng.randrange(15, 66, 5))
            window_close = window_open + float(rng.randrange(55, 91, 5))
            service = round(3.5 + demand * 0.75 + rng.uniform(0.0, 1.5), 1)
            stations.append(Station(
                station_id=index,
                name=self.station_names[index],
                distance_km=self.distances[index],
                demand=demand,
                window_open=window_open,
                window_close=window_close,
                service_minutes=service,
            ))
        return stations

    def _generate_segment_times(self) -> list[float]:
        times = []
        for start, end in zip(self.distances[:-1], self.distances[1:]):
            # 站间运行按 38 km/h 估算，另计 0.35 分钟停站损耗。
            times.append(round((end - start) / 38.0 * 60.0 + 0.35, 2))
        return times

    def travel_time(self, origin: int, destination: int) -> float:
        return abs(self.prefix_times[destination] - self.prefix_times[origin])

    def train_departure(self, station_id: int, direction: int, number: int) -> float:
        headway = self.config.headway_minutes
        if direction == 1:
            return FIRST_TRAIN_MINUTE + number * headway + self.prefix_times[station_id]
        terminal_departure = (
            FIRST_TRAIN_MINUTE + number * headway
            + self.line_travel_minutes + TURNAROUND_MINUTES
        )
        return terminal_departure + (
            self.line_travel_minutes - self.prefix_times[station_id]
        )

    def find_ride(self, origin: int, destination: int, ready: float) -> Ride:
        if origin == destination:
            raise ValueError("乘车站与下车站不能相同")
        direction = 1 if destination > origin else -1
        base = self.train_departure(origin, direction, 0)
        earliest = ready + BOARDING_BUFFER
        number = max(0, math.ceil((earliest - base - 1e-9) / self.config.headway_minutes))
        departure = self.train_departure(origin, direction, number)
        arrival = departure + self.travel_time(origin, destination)
        label = "上行" if direction == 1 else "下行"
        return Ride(
            origin=origin,
            destination=destination,
            direction=direction,
            train_number=number,
            train_id=f"{label}{number + 1:02d}",
            departure=departure,
            arrival=arrival,
        )

    def trip_load(self, route: list[int]) -> int:
        return sum(self.stations[station_id].demand for station_id in route)


def format_clock(minutes: float) -> str:
    total = int(round(OPERATION_START_HOUR * 60 + minutes))
    return f"{total // 60:02d}:{total % 60:02d}"


def evaluate(routes: list[list[list[int]]], problem: MetroProblem) -> Schedule:
    """把站点分配方案解码为可执行时间线，并计算目标函数。"""
    schedule = Schedule(routes=deepcopy(routes))
    schedule.vehicle_completion = [0.0] * problem.config.vehicle_count

    for vehicle in range(problem.config.vehicle_count):
        current = 0.0
        current_station = 0
        for trip_index, route in enumerate(routes[vehicle]):
            if not route:
                continue
            load = problem.trip_load(route)
            if load > problem.config.vehicle_capacity:
                raise ValueError("检测到超出小车容量的趟次")

            if trip_index > 0:
                schedule.events.append(Event(
                    vehicle, trip_index, "reload", current, current + RELOAD_MINUTES,
                    0, 0, 0, packages=0, note="返回仓库后补货",
                ))
                current += RELOAD_MINUTES

            trip_start = current
            trip_train_ids: list[str] = []
            trip_deliveries_before = len(schedule.deliveries)

            for station_id in route:
                ride = problem.find_ride(current_station, station_id, current)
                if ride.departure > current + 1e-9:
                    schedule.events.append(Event(
                        vehicle, trip_index, "wait_train", current, ride.departure,
                        current_station, current_station, current_station,
                        packages=load, note="在站台等待最近可乘班次",
                    ))
                schedule.events.append(Event(
                    vehicle, trip_index, "ride", ride.departure, ride.arrival,
                    station_id, current_station, station_id, ride.train_id,
                    packages=load, note=f"乘坐 {ride.train_id}",
                ))
                trip_train_ids.append(ride.train_id)
                current = ride.arrival
                current_station = station_id
                station = problem.stations[station_id]
                late = max(0.0, current - station.window_close)
                service_start = max(current, station.window_open)
                if service_start > current + 1e-9:
                    schedule.events.append(Event(
                        vehicle, trip_index, "wait_window", current, service_start,
                        station_id, station_id, station_id, late_minutes=late,
                        packages=load, note="取件点尚未到期望开放时间",
                    ))
                service_end = service_start + station.service_minutes
                schedule.events.append(Event(
                    vehicle, trip_index, "service", service_start, service_end,
                    station_id, station_id, station_id, late_minutes=late,
                    packages=station.demand,
                    note=f"交付 {station.demand} 件包裹",
                ))
                schedule.deliveries.append(Delivery(
                    vehicle=vehicle,
                    trip=trip_index,
                    station_id=station_id,
                    station_name=station.name,
                    demand=station.demand,
                    arrival=current,
                    window_open=station.window_open,
                    window_close=station.window_close,
                    service_start=service_start,
                    service_end=service_end,
                    late_minutes=late,
                    train_id=ride.train_id,
                ))
                current = service_end

            ride = problem.find_ride(current_station, 0, current)
            if ride.departure > current + 1e-9:
                schedule.events.append(Event(
                    vehicle, trip_index, "wait_train", current, ride.departure,
                    current_station, current_station, current_station,
                    packages=0, note="送完本趟货物，等待返程列车",
                ))
            schedule.events.append(Event(
                vehicle, trip_index, "ride", ride.departure, ride.arrival,
                0, current_station, 0, ride.train_id,
                packages=0, note=f"乘坐 {ride.train_id} 返回仓库",
            ))
            trip_train_ids.append(ride.train_id)
            current = ride.arrival
            current_station = 0
            trip_late = sum(
                item.late_minutes for item in schedule.deliveries[trip_deliveries_before:]
            )
            schedule.trips.append(Trip(
                vehicle=vehicle,
                trip=trip_index,
                route=route.copy(),
                route_names="中心仓库 → " + " → ".join(
                    problem.station_names[item] for item in route
                ) + " → 中心仓库",
                packages=load,
                start=trip_start,
                end=current,
                train_ids=" / ".join(trip_train_ids),
                late_minutes=trip_late,
            ))

        schedule.vehicle_completion[vehicle] = current

    schedule.makespan = max(schedule.vehicle_completion, default=0.0)
    schedule.total_lateness = sum(item.late_minutes for item in schedule.deliveries)
    schedule.total_wait = sum(
        item.end - item.start for item in schedule.events
        if item.kind in {"wait_train", "wait_window"}
    )
    schedule.total_ride = sum(
        item.end - item.start for item in schedule.events if item.kind == "ride"
    )
    schedule.total_service = sum(
        item.end - item.start for item in schedule.events if item.kind == "service"
    )
    schedule.objective = (
        schedule.makespan + problem.config.penalty_weight * schedule.total_lateness
    )
    return schedule


def build_baseline(problem: MetroProblem) -> list[list[list[int]]]:
    """顺序装载基准：按站号装满即走，趟次轮流分配给车辆。"""
    trips: list[list[int]] = []
    route: list[int] = []
    load = 0
    for station in problem.stations[1:]:
        if route and load + station.demand > problem.config.vehicle_capacity:
            trips.append(route)
            route = []
            load = 0
        route.append(station.station_id)
        load += station.demand
    if route:
        trips.append(route)

    routes = [[] for _ in range(problem.config.vehicle_count)]
    for index, trip in enumerate(trips):
        routes[index % problem.config.vehicle_count].append(trip)
    return routes


def _random_initial(problem: MetroProblem, rng: random.Random) -> list[list[list[int]]]:
    station_ids = [station.station_id for station in problem.stations[1:]]
    rng.shuffle(station_ids)
    trips: list[list[int]] = []
    route: list[int] = []
    load = 0
    for station_id in station_ids:
        demand = problem.stations[station_id].demand
        if route and (load + demand > problem.config.vehicle_capacity or rng.random() < 0.12):
            trips.append(route)
            route = []
            load = 0
        route.append(station_id)
        load += demand
    if route:
        trips.append(route)
    routes = [[] for _ in range(problem.config.vehicle_count)]
    for trip in trips:
        vehicle = rng.randrange(problem.config.vehicle_count)
        insert_at = rng.randint(0, len(routes[vehicle]))
        routes[vehicle].insert(insert_at, trip)
    return routes


def _time_window_initial(problem: MetroProblem) -> list[list[list[int]]]:
    ordered = sorted(problem.stations[1:], key=lambda item: (item.window_close, item.station_id))
    trips: list[list[int]] = []
    route: list[int] = []
    load = 0
    for station in ordered:
        if route and load + station.demand > problem.config.vehicle_capacity:
            trips.append(route)
            route = []
            load = 0
        route.append(station.station_id)
        load += station.demand
    if route:
        trips.append(route)
    routes = [[] for _ in range(problem.config.vehicle_count)]
    for index, trip in enumerate(trips):
        routes[index % problem.config.vehicle_count].append(trip)
    return routes


def _all_trip_positions(routes: list[list[list[int]]]) -> list[tuple[int, int]]:
    return [
        (vehicle, trip)
        for vehicle, vehicle_trips in enumerate(routes)
        for trip in range(len(vehicle_trips))
        if routes[vehicle][trip]
    ]


def _remove_empty_trips(routes: list[list[list[int]]]) -> None:
    for vehicle in range(len(routes)):
        routes[vehicle] = [trip for trip in routes[vehicle] if trip]


def neighbor(
    routes: list[list[list[int]]], problem: MetroProblem, rng: random.Random,
) -> list[list[list[int]]]:
    """生成邻域解，保持每个站点恰好出现一次且各趟容量可行。"""
    candidate = deepcopy(routes)
    positions = _all_trip_positions(candidate)
    if not positions:
        return candidate
    operation = rng.choices(
        ["relocate", "swap", "reverse", "new_trip", "move_trip", "swap_trips"],
        weights=[28, 22, 12, 10, 16, 12],
    )[0]

    if operation == "reverse":
        vehicle, trip = rng.choice(positions)
        route = candidate[vehicle][trip]
        if len(route) >= 2:
            left, right = sorted(rng.sample(range(len(route)), 2))
            route[left:right + 1] = reversed(route[left:right + 1])
        return candidate

    if operation in {"move_trip", "swap_trips"}:
        source = rng.choice(positions)
        source_vehicle, source_trip = source
        if operation == "move_trip":
            moving = candidate[source_vehicle].pop(source_trip)
            target_vehicle = rng.randrange(problem.config.vehicle_count)
            insert_at = rng.randint(0, len(candidate[target_vehicle]))
            candidate[target_vehicle].insert(insert_at, moving)
        else:
            target = rng.choice(positions)
            target_vehicle, target_trip = target
            candidate[source_vehicle][source_trip], candidate[target_vehicle][target_trip] = (
                candidate[target_vehicle][target_trip], candidate[source_vehicle][source_trip]
            )
        _remove_empty_trips(candidate)
        return candidate

    source_vehicle, source_trip = rng.choice(positions)
    source_route = candidate[source_vehicle][source_trip]
    source_index = rng.randrange(len(source_route))
    station_id = source_route[source_index]
    demand = problem.stations[station_id].demand

    if operation == "new_trip":
        source_route.pop(source_index)
        target_vehicle = rng.randrange(problem.config.vehicle_count)
        new_trip = [station_id]
        insert_at = rng.randint(0, len(candidate[target_vehicle]))
        candidate[target_vehicle].insert(insert_at, new_trip)
        _remove_empty_trips(candidate)
        return candidate

    positions = _all_trip_positions(candidate)
    target_vehicle, target_trip = rng.choice(positions)
    target_route = candidate[target_vehicle][target_trip]

    if operation == "swap":
        target_index = rng.randrange(len(target_route))
        other_station = target_route[target_index]
        if (source_vehicle, source_trip) != (target_vehicle, target_trip):
            source_load = problem.trip_load(source_route)
            target_load = problem.trip_load(target_route)
            other_demand = problem.stations[other_station].demand
            if (source_load - demand + other_demand > problem.config.vehicle_capacity
                    or target_load - other_demand + demand > problem.config.vehicle_capacity):
                return candidate
        source_route[source_index], target_route[target_index] = other_station, station_id
        return candidate

    # relocate：同趟内相当于调整访问顺序，跨趟则检查目标趟容量。
    if (source_vehicle, source_trip) == (target_vehicle, target_trip):
        station_id = source_route.pop(source_index)
        insert_at = rng.randint(0, len(source_route))
        source_route.insert(insert_at, station_id)
        return candidate
    if problem.trip_load(target_route) + demand > problem.config.vehicle_capacity:
        return candidate
    source_route.pop(source_index)
    insert_at = rng.randint(0, len(target_route))
    target_route.insert(insert_at, station_id)
    _remove_empty_trips(candidate)
    return candidate


def optimize(problem: MetroProblem) -> tuple[Schedule, Schedule, list[dict[str, float]]]:
    """多起点模拟退火，返回基准方案、最优方案和收敛记录。"""
    rng = random.Random(problem.config.seed + 20261129)
    baseline_routes = build_baseline(problem)
    baseline = evaluate(baseline_routes, problem)
    best = deepcopy(baseline)
    best_cost = best.objective
    history: list[dict[str, float]] = [{
        "iteration": 0, "objective": round(best.objective, 3),
        "makespan": round(best.makespan, 3), "lateness": round(best.total_lateness, 3),
    }]

    restarts = 3
    per_restart = max(100, problem.config.iterations // restarts)
    initial_builders = [build_baseline, _time_window_initial]
    global_iteration = 0

    for restart in range(restarts):
        if restart < len(initial_builders):
            current_routes = initial_builders[restart](problem)
        else:
            current_routes = _random_initial(problem, rng)
        current = evaluate(current_routes, problem)
        current_cost = current.objective
        if current_cost < best_cost:
            best, best_cost = deepcopy(current), current_cost

        for step in range(per_restart):
            global_iteration += 1
            fraction = step / max(1, per_restart - 1)
            temperature = 9.0 * (0.025 / 9.0) ** fraction
            candidate_routes = neighbor(current_routes, problem, rng)
            candidate = evaluate(candidate_routes, problem)
            delta = candidate.objective - current_cost
            if delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-9)):
                current_routes = candidate_routes
                current = candidate
                current_cost = candidate.objective
                if current_cost < best_cost - 1e-9:
                    best = deepcopy(current)
                    best_cost = current_cost
            if global_iteration % 20 == 0:
                history.append({
                    "iteration": global_iteration,
                    "objective": round(best.objective, 3),
                    "makespan": round(best.makespan, 3),
                    "lateness": round(best.total_lateness, 3),
                })

    history.append({
        "iteration": global_iteration,
        "objective": round(best.objective, 3),
        "makespan": round(best.makespan, 3),
        "lateness": round(best.total_lateness, 3),
    })
    return baseline, best, history


def validate_schedule(schedule: Schedule, problem: MetroProblem) -> list[str]:
    """返回约束校验错误列表；空列表表示通过。"""
    errors: list[str] = []
    delivered = [item.station_id for item in schedule.deliveries]
    expected = set(range(1, len(problem.stations)))
    if set(delivered) != expected or len(delivered) != len(expected):
        errors.append("站点服务次数不满足每个配送站恰好一次")

    for trip in schedule.trips:
        if trip.packages > problem.config.vehicle_capacity:
            errors.append(f"小车 {trip.vehicle + 1} 第 {trip.trip + 1} 趟超载")
        if not trip.route or trip.route[0] == 0 or trip.route[-1] == 0:
            errors.append("趟次路线格式异常")

    for vehicle in range(problem.config.vehicle_count):
        events = [item for item in schedule.events if item.vehicle == vehicle]
        previous_end = 0.0
        for event in events:
            if event.start < previous_end - 1e-7 or event.end < event.start - 1e-7:
                errors.append(f"小车 {vehicle + 1} 存在时间线重叠")
                break
            previous_end = max(previous_end, event.end)

    if abs(schedule.objective - (
        schedule.makespan + problem.config.penalty_weight * schedule.total_lateness
    )) > 1e-7:
        errors.append("目标函数计算不一致")
    return errors
