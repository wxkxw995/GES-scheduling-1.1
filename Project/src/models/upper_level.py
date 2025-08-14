# -*- coding: utf-8 -*-
"""
Upper Level Optimization Model (hourly, 24 vars)
Targets: [maximize] economic benefit, [minimize] carbon emission, [minimize] peak-valley difference
"""

import numpy as np
import geatpy as ea
from config.system_params import SystemConfig


class UpperLevelProblem(ea.Problem):
    """
    决策变量 x[h] (h=0..23)，正值=放电功率(MW)，负值=充电功率(MW)
    约束：
      - 功率上下限：min_charge ≤ x[h] ≤ max_discharge
      - 爬坡率：|x[h]-x[h-1]| ≤ ramp_rate
      - 日能量平衡（简化）：∑ x[h] ≈ 0（允许微小偏差）
    目标：
      1) 经济性最大：收益=∑(放电×电价) - ∑(充电×电价×η_ch)
      2) 碳排最小：充电电量 × 排放因子
      3) 峰谷差最小：净负荷经 x 调整后的日峰谷差
    """

    def __init__(self,
                 config=None,
                 renewable_data=None,
                 load_data=None,
                 price_data=None,
                 **kwargs):

        self.cfg = config if isinstance(config, dict) else {}

        # ---- 数据（应为 24 点；若是 96 点，以每小时整点或均值聚合到 24） ----
        def _to_24(a, name="data"):
            if a is None:
                return np.zeros(24, dtype=float)
            a = np.asarray(a).reshape(-1).astype(float)
            if a.size == 24:
                return a
            if a.size == 96:
                # 你前面主流程已抽取整点；这里兜底用每小时均值
                return a.reshape(24, 4).mean(axis=1)
            raise ValueError(f"{name} 需 24 或 96 点，实际 {a.size}")

        self.wind = _to_24(renewable_data.get('wind') if isinstance(renewable_data, dict) else None, "wind")
        self.solar = _to_24(renewable_data.get('solar') if isinstance(renewable_data, dict) else None, "solar")
        self.load = _to_24(load_data, "load")
        self.price = _to_24(price_data, "price")

        # ---- 参数 ----
        ges = SystemConfig.GES_PARAMS
        self.eta_charge = self.cfg.get('efficiency', ges.get('efficiency', 0.94))  # 仅在充电时使用
        # 功率上下限（MW）：负=充电，正=放电
        min_charge = -float(self.cfg.get('upper_bounds', {}).get('max_charge_mw',
                           ges.get('max_charge_mw', 20.0)))
        max_discharge = float(self.cfg.get('upper_bounds', {}).get('max_discharge_mw',
                           ges.get('max_discharge_mw', 20.0)))
        self.power_lb = min_charge
        self.power_ub = max_discharge

        self.ramp_rate = float(self.cfg.get('constraint_params', {}).get('ramp_rate', 10.0))  # MW/小时
        self.energy_balance_tol = float(self.cfg.get('constraint_params', {}).get('energy_tol', 1.0))  # MW·h

        # ---- geatpy Problem ----
        name = 'UpperLevelProblem'
        M = 3
        Dim = 24
        maxormins = [-1, 1, 1]  # 经济性最大；碳排/峰谷差最小
        lb = [self.power_lb] * Dim
        ub = [self.power_ub] * Dim
        varTypes = [0] * Dim
        lbin = [1] * Dim
        ubin = [1] * Dim

        ea.Problem.__init__(self, name, M, maxormins, Dim, varTypes, lb, ub, lbin, ubin)

        # 预先计算基准净负荷
        self.net_load_base = np.maximum(self.load - (self.wind + self.solar), 0.0)

    def aimFunc(self, pop):
        X = pop.Phen  # (N, 24)
        N = X.shape[0]

        econ = np.zeros((N, 1), dtype=float)
        carbon = np.zeros((N, 1), dtype=float)
        pvd = np.zeros((N, 1), dtype=float)  # peak-valley diff

        # 先算约束违反，便于必要时加入小惩罚
        CV = self._calc_constraints(X)  # (N, K)

        for i in range(N):
            x = X[i]  # 24h 功率
            # 经济性
            rev = (np.maximum(x, 0.0) * self.price).sum()              # 放电收益
            cost = (np.maximum(-x, 0.0) * self.price * self.eta_charge).sum()  # 充电成本（折算）
            econ[i, 0] = rev - cost

            # 碳排（仅充电）
            emission_factor = 0.5919  # kgCO2/kWh（示例）
            carbon[i, 0] = (np.maximum(-x, 0.0) * emission_factor).sum()  # 以 MWh 为1小时

            # 峰谷差：净负荷 + 充放电调整后的峰谷差
            adj = self.net_load_base.copy()
            adj = adj - np.maximum(x, 0.0) + np.maximum(-x, 0.0) * self.eta_charge
            pvd[i, 0] = float(adj.max() - adj.min())

        # 也可对显著违规个体加入轻惩罚（保持量级，不喧宾夺主）
        # total_violation = CV.clip(min=0).sum(axis=1, keepdims=True)
        # econ -= 0.001 * total_violation
        # carbon += 0.001 * total_violation
        # pvd += 0.001 * total_violation

        pop.ObjV = np.hstack([econ, carbon, pvd])
        pop.CV = CV

    def _calc_constraints(self, X):
        N = X.shape[0]
        K = 2  # [爬坡/能量平衡]
        CV = np.zeros((N, K), dtype=float)

        for i in range(N):
            x = X[i]
            # (1) 爬坡率
            if x.size > 1:
                ramp_violate = np.maximum(np.abs(np.diff(x)) - self.ramp_rate, 0.0).sum()
            else:
                ramp_violate = 0.0
            CV[i, 0] = ramp_violate

            # (2) 日能量平衡
            CV[i, 1] = max(abs(x.sum()) - self.energy_balance_tol, 0.0)

        return CV
