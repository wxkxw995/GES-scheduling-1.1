# -*- coding: utf-8 -*-
"""
Lower Level Optimization Model (15-min resolution, hourly caps from upper level)
Author: wxkxw995
Date: 2025-08-14
"""

import numpy as np
import geatpy as ea
from config.system_params import SystemConfig


class LowerLevelProblem(ea.Problem):
    """
    下层优化（15min 粒度）
    目标：
      1. 最大化运行经济效益
      2. 最小化弃风弃光（简化）
      3. 最小化启停次数（简化）
    约束（15min）：
      - 功率上限：∑机组出力(t) ≤ max(上层上限(t), 0)
      - 充电窗口（上层<0）：∑机组出力(t) = 0
      - SOC 路径边界：energy_path_96 ∈ [soc_min_96, soc_max_96]
      - 机组最小出力：开机则 ≥ 最小技术出力
      - 备用率
    """

    def __init__(self,
                 config=None,
                 upper_level_vars_96=None,  # ndarray (96,)
                 soc_bounds_96=None,        # dict: {'energy_path','soc_min_path','soc_max_path'} (96,)
                 renewable_data=None,
                 load_data=None,
                 price_data=None,
                 **kwargs):

        self.config = config or SystemConfig

        # 时间尺度 - 15分钟间隔，一天96个点
        self.T = 96

        # 上层功率上限（96 点）- 从24小时边界扩展而来
        self.upper_vars = np.asarray(upper_level_vars_96) if upper_level_vars_96 is not None else None
        if self.upper_vars is not None and self.upper_vars.size != self.T:
            raise ValueError(f"upper_level_vars_96 长度={self.upper_vars.size}，应为 {self.T}")

        # SOC 边界（96 点）
        self.soc_bounds = soc_bounds_96 or {}

        # 验证SOC边界数据完整性
        required_keys = ['energy_path', 'soc_min_path', 'soc_max_path']
        for key in required_keys:
            if key in self.soc_bounds:
                data = np.asarray(self.soc_bounds[key])
                if data.size != self.T:
                    raise ValueError(f"soc_bounds['{key}'] 长度={data.size}，应为 {self.T}")

        # 数据：若为 24 点，自动 repeat(4) 至 96 点
        def _to_96(x, name="data"):
            if x is None:
                return None
            a = np.asarray(x).reshape(-1)
            if a.size == 96:
                return a
            if a.size == 24:
                return np.repeat(a, 4)
            raise ValueError(f"{name} 需 24 或 96 点，实际 {a.size}")

        # 处理可再生能源数据
        self.renewable_data = {}
        if isinstance(renewable_data, dict):
            for k in ['wind', 'solar']:
                if k in renewable_data and renewable_data[k] is not None:
                    try:
                        self.renewable_data[k] = _to_96(renewable_data[k], f"renewable_data['{k}']")
                    except ValueError as e:
                        print(f"警告: {e}, 使用零值替代")
                        self.renewable_data[k] = np.zeros(self.T)

        # 处理负荷和电价数据
        try:
            self.load_96 = _to_96(load_data, "load_data") if load_data is not None else np.zeros(self.T)
        except ValueError as e:
            print(f"警告: {e}, 使用零值替代")
            self.load_96 = np.zeros(self.T)

        try:
            self.price_96 = _to_96(price_data, "price_data") if price_data is not None else np.ones(self.T)
        except ValueError as e:
            print(f"警告: {e}, 使用单位电价替代")
            self.price_96 = np.ones(self.T)

        # 系统参数
        self.num_units = 33
        self.unit_rated_power = 1.0  # MW
        self.min_tech_output_ratio = 0.2
        self.reserve_ratio_min = 0.15

        # 获取效率参数
        if isinstance(self.config, dict):
            self.efficiency = self.config.get('efficiency', 0.94)
        else:
            self.efficiency = getattr(SystemConfig, 'GES_PARAMS', {}).get('efficiency', 0.94)

        # 初始化遗传算法问题
        name = 'LowerLevelProblem'
        M = 3  # 三个目标

        # 决策变量：每 15min × 每台机组出力（MW）
        Dim = self.T * self.num_units  # 96 * 33 = 3168
        maxormins = [-1, 1, 1]  # 最大化经济效益，最小化弃风弃光，最小化启停次数

        # 变量边界
        lb = [0.0] * Dim  # 下界：机组出力非负
        ub = [self.unit_rated_power] * Dim  # 上界：单机额定功率
        varTypes = [0] * Dim  # 连续变量
        lbin = [1] * Dim  # 包含下界
        ubin = [1] * Dim  # 包含上界

        ea.Problem.__init__(self, name, M, maxormins, Dim, varTypes, lb, ub, lbin, ubin)

    # -----------------
    # 目标函数
    # -----------------
    def aimFunc(self, pop):
        """计算三个目标函数"""
        Vars = pop.Phen  # (pop_size, Dim)
        pop_size = Vars.shape[0]

        # 初始化目标函数矩阵
        economic_benefit = np.zeros((pop_size, 1))
        renewable_curtail = np.zeros((pop_size, 1))
        start_stop_count = np.zeros((pop_size, 1))

        # 时间和经济参数
        dt = 0.25  # 小时 (15分钟)
        kwh = 1000.0  # MW到kW的转换
        maint_cost = 0.02  # 运维成本 元/kWh
        dep_rate = 0.05  # 年折旧率

        # 电价数据
        price = self.price_96

        # 可再生能源数据
        ren96 = None
        if isinstance(self.renewable_data, dict):
            wind = np.asarray(self.renewable_data.get('wind', 0.0))
            solar = np.asarray(self.renewable_data.get('solar', 0.0))
            if np.isscalar(wind):
                wind = np.full(self.T, wind)
            if np.isscalar(solar):
                solar = np.full(self.T, solar)
            ren96 = wind + solar

        # 计算每个个体的目标函数
        for i in range(pop_size):
            # 重构决策变量：[96, 33] - 每个时刻每台机组的出力
            mat = Vars[i, :].reshape(self.T, self.num_units)
            q_output = mat.sum(axis=1)  # 每个时刻的总出力 [96,]

            # 目标1: 经济效益（最大化）
            revenue = (q_output * self.efficiency * price * kwh * dt).sum()
            maint = (q_output * maint_cost * kwh * dt).sum()
            deprec = (q_output * (dep_rate / 365.0) * 100.0 * dt).sum()
            economic_benefit[i, 0] = revenue - maint - deprec

            # 目标2: 弃风弃光（最小化）
            if ren96 is not None and ren96.size == self.T:
                curtail = np.maximum(ren96 - q_output, 0.0).sum() * dt
                renewable_curtail[i, 0] = curtail
            else:
                renewable_curtail[i, 0] = 0.0

            # 目标3: 启停次数（最小化，简化）
            on_off = (mat > 1e-6).astype(int)
            changes = np.abs(np.diff(on_off, axis=0)).sum()
            start_stop_count[i, 0] = changes

        pop.ObjV = np.hstack([economic_benefit, renewable_curtail, start_stop_count])
        pop.CV = self._calculate_operation_constraints(Vars)

    # -----------------
    # 约束函数
    # -----------------
    def _calculate_operation_constraints(self, Vars):
        """
        计算运行约束：
          (1) 功率上限：∑unit_p[t] ≤ max(upper[t], 0)
          (2) 充电窗口（upper<0）：∑unit_p[t] = 0
          (3) SOC 边界：根据 “上层充电功率 + 下层放电功率” 积分得到能量路径，并与上下界比较
          (4) 机组最小技术出力：开机则 ≥ min_tech
          (5) 备用率约束
        返回 CV: (pop_size, K) ≤ 0 满足约束
        """
        pop_size = Vars.shape[0]
        K = 5
        CV = np.zeros((pop_size, K), dtype=float)

        # 上层边界（96点）
        up = self.upper_vars if self.upper_vars is not None else np.zeros(self.T, dtype=float)
        cap_q = np.maximum(up, 0.0)  # 放电上限（非负）
        charge_q = np.maximum(-up, 0.0)  # 充电功率（正值表示充电）
        charge_mask = (up < 0.0)  # 充电窗口

        # 系统与SOC参数
        try:
            cfg = SystemConfig.GES_PARAMS
            eff = float(cfg.get('efficiency', 0.94))
            capacity = float(cfg.get('max_capacity_mwh', 800.0))
            energy0 = float(cfg.get('initial_energy_mwh', 500.0))
            soc_min_val = float(cfg.get('soc_min', 0.1)) * capacity
            soc_max_val = float(cfg.get('soc_max', 0.9)) * capacity
        except Exception:
            eff, capacity, energy0 = 0.94, 800.0, 500.0
            soc_min_val, soc_max_val = 0.1 * capacity, 0.9 * capacity

        dt = 0.25
        min_tech = self.min_tech_output_ratio * self.unit_rated_power
        total_capacity = self.num_units * self.unit_rated_power

        for i in range(pop_size):
            # 决策矩阵与总出力
            mat = Vars[i, :].reshape(self.T, self.num_units)
            q_output = mat.sum(axis=1)  # 每15分钟总放电功率（MW）

            # (1) 功率上限
            exceed = np.maximum(q_output - cap_q, 0.0)
            CV[i, 0] = exceed.sum()

            # (2) 充电窗口强制为0出力
            if np.any(charge_mask):
                CV[i, 1] = np.abs(q_output[charge_mask]).sum()
            else:
                CV[i, 1] = 0.0

            # (3) SOC 边界：根据上下层共同作用积分
            energy = energy0
            below, above = 0.0, 0.0
            for t in range(self.T):
                # 充电：上层给定 charge_q[t]，折算效率；放电：下层 q_output[t]
                energy += charge_q[t] * eff * dt
                energy -= q_output[t] * dt

                if energy < soc_min_val:
                    below += (soc_min_val - energy)
                elif energy > soc_max_val:
                    above += (energy - soc_max_val)
            CV[i, 2] = below + above

            # (4) 机组最小技术出力
            violation = 0.0
            for j in range(self.num_units):
                unit_p = mat[:, j]
                low_mask = (unit_p > 1e-6) & (unit_p < min_tech)
                if np.any(low_mask):
                    violation += np.sum(min_tech - unit_p[low_mask])
            CV[i, 3] = violation

            # (5) 备用率
            reserve_shortage = 0.0
            for t in range(self.T):
                used_capacity = q_output[t]
                available_reserve = total_capacity - used_capacity
                required_reserve = self.reserve_ratio_min * total_capacity
                if available_reserve < required_reserve:
                    reserve_shortage += (required_reserve - available_reserve)
            CV[i, 4] = reserve_shortage

        return CV

    def _validate_solution(self, variables: np.ndarray) -> dict:
        """验证解的可行性，返回约束违反统计"""
        mat = variables.reshape(self.T, self.num_units)
        q_output = mat.sum(axis=1)

        violations = {}
        if self.upper_vars is not None:
            cap_q = np.maximum(self.upper_vars, 0.0)
            power_violations = np.maximum(q_output - cap_q, 0.0)
            violations['power_limit'] = power_violations.sum()

        if self.upper_vars is not None:
            charge_mask = (self.upper_vars < 0.0)
            if np.any(charge_mask):
                violations['charge_window'] = np.abs(q_output[charge_mask]).sum()

        violations['unit_limits'] = np.sum(np.maximum(mat - self.unit_rated_power, 0.0))
        return violations
