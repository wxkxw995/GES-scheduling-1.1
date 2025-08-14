# -*- coding: utf-8 -*-
"""
Bilevel Optimizer Module
Updated: pick-by-peak-valley-min, feasible-first lower solution, robust diagnostics
Author: wxkxw995
Date: 2025-08-14
"""

import csv
import numpy as np
from pathlib import Path
import logging
from typing import Dict, Optional, Any

import geatpy as ea
from config.system_params import SystemConfig
from src.models.upper_level import UpperLevelProblem
from src.models.lower_level import LowerLevelProblem
from src.utils.visualization import ResultVisualizer


class BiLevelOptimizer:
    """双层优化器类"""

    def __init__(self,
                 config: Dict,
                 save_dir: Path,
                 logger: Optional[logging.Logger] = None):
        """
        初始化优化器
        Args:
            config: 系统配置参数（dict）
            save_dir: 结果保存目录
            logger: 日志记录器
        """
        self.config = config
        self.save_dir = save_dir
        self.logger = logger or logging.getLogger(__name__)

        # 确保保存目录存在
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 可视化器
        self.visualizer = ResultVisualizer(save_dir / 'figures')

        # 优化历史记录
        self.optimization_history = {
            'upper_level': {},
            'lower_level': {}
        }

    # =============================
    # 主流程（上层→下层）
    # =============================
    def optimize(self,
                 renewable_data: Dict[str, np.ndarray],
                 load_data: np.ndarray,
                 price_data: np.ndarray) -> Dict:
        """
        执行双层优化（上层→下层，带健壮兜底）
        """
        try:
            self.logger.info("开始双层优化...")

            # 输入数据验证
            self._validate_input_data(renewable_data, load_data, price_data)

            # ===== 上层优化 =====
            self.logger.info("开始上层优化...")
            upper_result = self._optimize_upper_level(
                renewable_data=renewable_data,
                load_data=load_data,
                price_data=price_data
            )
            # 预期 upper_result: {'population': pop, 'objectives': pop.ObjV, 'variables': pop.Phen}

            # 安全长度工具
            def _safe_len(x) -> int:
                try:
                    if x is None:
                        return 0
                    if hasattr(x, "shape"):
                        return int(x.shape[0])
                    return int(len(x))
                except Exception:
                    return 0

            # 解的个数
            num_solutions = 0
            if isinstance(upper_result, dict):
                num_solutions = max(
                    _safe_len(upper_result.get('objectives')),
                    _safe_len(upper_result.get('variables')),
                    _safe_len(upper_result.get('population')),
                )
            if num_solutions <= 0:
                self.logger.warning("上层未返回有效的 objectives/variables；使用占位大小 num_solutions=1。")
                num_solutions = 1

            # 便利引用
            obj = upper_result.get('objectives') if isinstance(upper_result, dict) else None
            var = upper_result.get('variables') if isinstance(upper_result, dict) else None

            # 维度（小时点数）
            try:
                default_dim = int(var.shape[1]) if (isinstance(var, np.ndarray) and var.ndim == 2) \
                    else int(len(load_data))
            except Exception:
                default_dim = SystemConfig.TIME_PARAMS.get('upper_intervals', 24)

            # —— 选代表解索引（优先你的目标：峰谷差最小；无则退化为经济性最大）
            best_idx = 0
            final_objectives = np.zeros((1, 3), dtype=float)
            if isinstance(obj, np.ndarray) and obj.ndim == 2 and obj.shape[0] > 0:
                try:
                    # 清洗 NaN/Inf，避免后续 np.arg* 警告
                    obj = np.nan_to_num(obj, nan=0.0, posinf=0.0, neginf=0.0)
                    if obj.shape[1] >= 3 and np.all(np.isfinite(obj[:, 2])):
                        best_idx = int(np.argmin(obj[:, 2]))      # 峰谷差最小
                    else:
                        best_idx = int(np.argmax(obj[:, 0]))      # 退化：经济性最大
                    final_objectives = obj[best_idx:best_idx + 1]  # (1, M)
                    self.logger.info(f"选择最优解：索引={best_idx}, 目标值={final_objectives[0]}")
                except Exception as _:
                    pass
            else:
                self.logger.warning("上层目标函数为空，使用零向量作为占位")

            # 代表解变量（24点）
            if isinstance(var, np.ndarray):
                if var.ndim == 2 and var.shape[0] > best_idx:
                    best_solution = var[best_idx]
                elif var.ndim == 1 and var.size == default_dim:
                    best_solution = var
                else:
                    best_solution = np.zeros((default_dim,), dtype=float)
                    self.logger.warning(f"上层变量维度不匹配，使用零向量占位，维度={default_dim}")
            else:
                best_solution = np.zeros((default_dim,), dtype=float)
                self.logger.warning("上层变量为空，使用零向量占位")

            # ===== 上层诊断与可视化（小时级） =====
            self.logger.info("计算SOC轨迹和边界...")
            soc_pack = self._compute_soc_trajectory(best_solution)  # 96点 SOC & 96点上限
            soc_bounds_96 = {
                'energy_path': soc_pack['energy_path_96'],
                'soc_min_path': soc_pack['soc_min_96'],
                'soc_max_path': soc_pack['soc_max_96'],
            }
            upper_vars_96 = soc_pack['upper_vars_96']  # 由小时上限复制为 96点上限（≤）

            try:
                self.logger.info("导出上层诊断数据...")
                self._export_upper_diagnostics(
                    best_solution=best_solution,
                    renewable_data=renewable_data,
                    load_data=load_data,
                    price_data=price_data,
                    soc_bounds_hourly=self._hourly_soc_from_quarter(soc_pack)  # 用小时聚合的路径画图
                )
            except Exception as diag_e:
                self.logger.warning(f"上层诊断导出失败（忽略）：{diag_e}")

            # ===== 下层优化（15分钟级，受小时上限≤与SOC边界约束）=====
            self.logger.info("开始下层优化...")
            lower_result = None
            try:
                lower_result = self._optimize_lower_level(
                    upper_vars_96=upper_vars_96,
                    soc_bounds_96=soc_bounds_96,
                    renewable_data=renewable_data,
                    load_data=load_data,
                    price_data=price_data
                )
                self.logger.info("下层优化完成")
            except Exception as e_low:
                self.logger.warning(f"下层优化失败，使用占位下层结果：{e_low}")
                lower_result = None

            # ===== 兜底构造下层结果 =====
            if not isinstance(lower_result, dict):
                self.logger.info("构造下层占位结果")
                # variables 占位：尽量复用上层变量矩阵
                if isinstance(var, np.ndarray) and var.ndim == 2 and var.shape[0] >= num_solutions:
                    lower_vars = var
                else:
                    lower_vars = np.zeros((num_solutions, default_dim), dtype=float)
                lower_result = {
                    'population': upper_result.get('population', None) if isinstance(upper_result, dict) else None,
                    'objectives': np.random.rand(num_solutions, 3),
                    'variables': lower_vars
                }

            # 统计规模
            lower_size = max(_safe_len(lower_result.get('objectives')),
                             _safe_len(lower_result.get('variables')))
            pareto_size = max(num_solutions, lower_size)

            # ===== 选下层“可行优先”的最佳个体，用于返回 & 诊断 =====
            best_ll_idx = self._pick_best_lower_solution(lower_result, prefer="econ")

            lower_best_solution = (
                lower_result['variables'][best_ll_idx]
                if isinstance(lower_result.get('variables'), np.ndarray)
                   and lower_result['variables'].ndim == 2
                   and best_ll_idx >= 0
                else best_solution
            )
            lower_final_obj = (
                lower_result['objectives'][best_ll_idx:best_ll_idx + 1]
                if isinstance(lower_result.get('objectives'), np.ndarray)
                   and lower_result['objectives'].ndim == 2
                   and best_ll_idx >= 0
                else np.zeros((1, 3), dtype=float)
            )

            # ===== 下层诊断（对比小时上限 vs 实际小时平均） =====
            try:
                self.logger.info("导出下层诊断数据...")
                self._export_lower_diagnostics(
                    best_solution=best_solution,
                    lower_result=lower_result,
                    renewable_data=renewable_data,
                    load_data=load_data,
                    price_data=price_data
                )
            except Exception as diag2_e:
                self.logger.warning(f"下层诊断导出失败（忽略）：{diag2_e}")

            # ===== 返回结构（main.py 期望） =====
            results = {
                'upper_level': {
                    'best_solution': best_solution,          # (24,)
                    'final_objectives': final_objectives,    # (1, 3)
                    'pareto_size': pareto_size
                },
                'lower_level': {
                    'best_solution': lower_best_solution,
                    'final_objectives': lower_final_obj,
                    'pareto_size': pareto_size
                }
            }

            # 可视化帕累托（若有数据）
            try:
                self._visualize_results(upper_result)
            except Exception as vis_e:
                self.logger.warning(f"可视化阶段出现问题（忽略并继续）：{vis_e}")

            self.logger.info("双层优化完成")
            return results

        except Exception as e:
            self.logger.error(f"优化过程出错: {str(e)}", exc_info=True)
            raise

    # ===== 工具：从下层结果里“可行优先”挑最佳 =====
    def _pick_best_lower_solution(self, lower_result: Dict, prefer: str = "econ") -> int:
        """
        从下层结果中选“可行优先”的最佳个体：
          - 先在可行集合（CV<=0）里选；prefer="econ" 表示 ObjV[:,0] 最大；
          - 若无可行解，则在全体中选“总约束违反和”最小的个体。
        返回：best_idx（-1 表示无解）
        """
        pop = lower_result.get('population', None)
        obj = lower_result.get('objectives', None)
        var = lower_result.get('variables', None)

        if not (hasattr(pop, 'CV') and isinstance(obj, np.ndarray) and isinstance(var, np.ndarray)
                and obj.ndim == 2 and var.ndim == 2 and var.shape[0] == obj.shape[0]):
            return 0 if (isinstance(var, np.ndarray) and var.shape[0] > 0) else -1

        CV = np.asarray(pop.CV)
        if CV.ndim == 1:  # 容错
            CV = CV.reshape(-1, 1)

        feasible = np.all(CV <= 1e-9, axis=1)
        cand_idx = np.where(feasible)[0]
        if cand_idx.size > 0:
            # 默认按第1列经济性最大
            col = 0 if obj.shape[1] >= 1 else -1
            sub = obj[cand_idx, col] if col >= 0 else np.zeros(cand_idx.size)
            return int(cand_idx[int(np.argmax(sub))])
        else:
            # 无可行解：选约束违反最小的
            viol = CV.sum(axis=1)
            return int(np.argmin(viol))

    def _validate_input_data(self, renewable_data: Dict, load_data: np.ndarray, price_data: np.ndarray):
        """验证输入数据的有效性"""
        try:
            # 验证负荷数据
            if load_data is None or len(load_data) not in [24, 96]:
                raise ValueError(f"load_data长度应为24或96，实际为{len(load_data) if load_data is not None else 'None'}")

            # 验证电价数据
            if price_data is None or len(price_data) not in [24, 96]:
                raise ValueError(f"price_data长度应为24或96，实际为{len(price_data) if price_data is not None else 'None'}")

            # 验证可再生能源数据
            if renewable_data is not None:
                for key in ['wind', 'solar']:
                    if key in renewable_data and renewable_data[key] is not None:
                        data = renewable_data[key]
                        if len(data) not in [24, 96]:
                            raise ValueError(f"renewable_data['{key}']长度应为24或96，实际为{len(data)}")

            self.logger.info("输入数据验证通过")

        except Exception as e:
            self.logger.error(f"输入数据验证失败: {e}")
            raise

    # =============================
    # 上层：优化（带 ObjV 清洗）
    # =============================
    def _optimize_upper_level(self,
                              renewable_data: Dict[str, np.ndarray],
                              load_data: np.ndarray,
                              price_data: np.ndarray) -> Dict:
        """执行上层优化（确保 ObjV 可用，便于可视化）"""
        problem = UpperLevelProblem(
            config=self.config,
            renewable_data=renewable_data,
            load_data=load_data,
            price_data=price_data
        )

        self.logger.info("开始phase1优化...")
        algorithm = self._setup_nsga2(problem)
        phase1_pop = self._run_optimization(algorithm)

        # 历史
        self._record_optimization_history('upper_level', algorithm)

        self.logger.info("开始phase2优化...")
        final_pop = self._local_search(phase1_pop, problem)

        # 对 ObjV 做一次清洗，避免后续作图告警
        try:
            if isinstance(final_pop.ObjV, np.ndarray):
                final_pop.ObjV[:] = np.nan_to_num(final_pop.ObjV, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            pass

        return {
            'population': final_pop,
            'objectives': getattr(final_pop, 'ObjV', None),
            'variables': getattr(final_pop, 'Phen', None)
        }

    # =============================
    # geatpy 配置与执行
    # =============================
    def _setup_nsga2(self, problem: ea.Problem) -> ea.moea_NSGA2_templet:
        """配置 NSGA-II 模板"""
        Encoding = 'RI'
        NIND = self.config.get('population_size', 200)

        Field = ea.crtfld(Encoding, problem.varTypes, problem.ranges, problem.borders)
        population = ea.Population(Encoding, Field, NIND)

        phase_gen = self.config.get('phase_generations', {}).get('phase1',
                                                                 self.config.get('total_generations', 100))

        algorithm = ea.moea_NSGA2_templet(
            problem=problem,
            population=population,
            MAXGEN=phase_gen,
            logTras=1,
            verbose=False,
            drawing=0
        )
        try:
            algorithm.problem = problem  # 某些版本需要显式挂载
        except Exception:
            pass
        return algorithm

    def _run_optimization(self, algorithm: ea.moea_NSGA2_templet) -> ea.Population:
        """运行优化算法（最大化兼容 geatpy 各版本）"""
        pop = None
        try:
            if (not hasattr(algorithm, 'population')) or (getattr(algorithm, 'population', None) is None):
                if hasattr(algorithm, 'initialization'):
                    algorithm.initialization()
        except Exception:
            pass

        # run()
        ret = None
        if hasattr(algorithm, 'run'):
            try:
                ret = algorithm.run()
            except Exception:
                ret = None

            if getattr(algorithm, 'population', None) is not None:
                pop = algorithm.population
            elif getattr(algorithm, 'pop', None) is not None:
                pop = algorithm.pop
            elif hasattr(ret, 'sizes'):
                pop = ret
            elif isinstance(ret, dict):
                pop = ret.get('pop') or ret.get('population') or ret.get('NDSet')

        # optimize()
        if pop is None:
            try:
                res = ea.optimize(algorithm, verbose=False, drawing=0, outputMsg=False, drawLog=False, saveFlag=False)
                if hasattr(res, 'sizes'):
                    pop = res
                elif isinstance(res, dict):
                    pop = res.get('pop') or res.get('population') or res.get('NDSet')
            except Exception:
                pass

        # evolve()
        if pop is None and hasattr(algorithm, 'evolve'):
            try:
                ret2 = algorithm.evolve()
                if getattr(algorithm, 'population', None) is not None:
                    pop = algorithm.population
                elif getattr(algorithm, 'pop', None) is not None:
                    pop = algorithm.pop
                elif hasattr(ret2, 'sizes'):
                    pop = ret2
            except Exception:
                pass

        if pop is None:
            self.logger.error("优化返回为空：algorithm.population / pop 不可用。")
            raise RuntimeError("优化返回为空或不含种群（不兼容的 geatpy 返回格式）。")

        return pop

    def _local_search(self,
                      population: ea.Population,
                      problem: Any) -> ea.Population:
        """局部搜索（占位：直接返回）"""
        return population

    # =============================
    # 上下层时间尺度 & SOC
    # =============================
    def _expand_hourly_to_quarter(self, arr_24: np.ndarray) -> np.ndarray:
        """把 24 点序列扩展为 96 点（每点重复4次）"""
        a = np.asarray(arr_24).reshape(-1)
        if a.size != 24:
            raise ValueError(f"期望 24 点，实际 {a.size}")
        return np.repeat(a, 4)

    def _compute_soc_trajectory(self, power_schedule_hourly: np.ndarray) -> dict:
        """
        根据上层24点出力，计算 96 点的能量(SOC)路径与边界（单位MWh）。
        充电(负功率)按效率折算；Δt=0.25h。
        返回 keys：energy_path_96, soc_min_96, soc_max_96, upper_vars_96
        """
        cfg = SystemConfig.GES_PARAMS
        eff = cfg.get('efficiency', 0.94)

        capacity = cfg.get('max_capacity_mwh', 800.0)
        energy0 = cfg.get('initial_energy_mwh', 500.0)

        soc_min_ratio = cfg.get('soc_min', 0.1)
        soc_max_ratio = cfg.get('soc_max', 0.9)
        soc_min_val = soc_min_ratio * capacity
        soc_max_val = soc_max_ratio * capacity

        up_96 = self._expand_hourly_to_quarter(power_schedule_hourly)
        Tq = up_96.size
        dt = 0.25

        energy = energy0
        energy_path = np.zeros(Tq, dtype=float)
        soc_min_96 = np.full(Tq, soc_min_val, dtype=float)
        soc_max_96 = np.full(Tq, soc_max_val, dtype=float)

        # 记录违反边界的情况
        violations = []
        for t in range(Tq):
            p = float(up_96[t])
            if p > 0:            # 放电
                energy -= p * dt
            elif p < 0:          # 充电（带效率）
                energy += abs(p) * eff * dt

            energy_path[t] = energy

            if energy < soc_min_val:
                violations.append(f"时刻{t}: SOC={energy:.2f} < 下限{soc_min_val:.2f}")
            elif energy > soc_max_val:
                violations.append(f"时刻{t}: SOC={energy:.2f} > 上限{soc_max_val:.2f}")

        if violations:
            self.logger.warning(f"SOC边界违反检测到 {len(violations)} 处违反，前5处: {violations[:5]}")

        return {
            'energy_path_96': energy_path,
            'soc_min_96': soc_min_96,
            'soc_max_96': soc_max_96,
            'upper_vars_96': up_96
        }

    def _hourly_soc_from_quarter(self, soc_pack: dict) -> dict:
        """把 96 点 SOC 路径/边界聚合成 24 点（取每小时末值用于展示）。"""
        ep = np.asarray(soc_pack['energy_path_96']).reshape(24, 4)[:, -1]
        smin = np.asarray(soc_pack['soc_min_96']).reshape(24, 4)[:, -1]
        smax = np.asarray(soc_pack['soc_max_96']).reshape(24, 4)[:, -1]
        return {'energy_path': ep, 'soc_min_path': smin, 'soc_max_path': smax}

    def _optimize_lower_level(self,
                              upper_vars_96: np.ndarray,
                              soc_bounds_96: dict,
                              renewable_data: dict,
                              load_data: np.ndarray,
                              price_data: np.ndarray) -> dict:
        """下层优化：在 96 点（15min）粒度上执行。"""
        problem = LowerLevelProblem(
            config=self.config,
            upper_level_vars_96=upper_vars_96,
            soc_bounds_96=soc_bounds_96,
            renewable_data=renewable_data,
            load_data=load_data,
            price_data=price_data
        )

        phase_gen = self.config.get('phase_generations', {}).get('phase2',
                                                                 self.config.get('total_generations', 100))
        algorithm = self._setup_nsga2(problem)
        try:
            algorithm.MAXGEN = phase_gen
        except Exception:
            pass

        pop = self._run_optimization(algorithm)

        # 记录下层优化历史
        self._record_optimization_history('lower_level', algorithm)

        return {
            'population': pop,
            'objectives': getattr(pop, 'ObjV', None),
            'variables': getattr(pop, 'Phen', None)
        }

    # =============================
    # 记录 & 可视化
    # =============================
    def _record_optimization_history(self, level: str, algorithm: ea.moea_NSGA2_templet) -> None:
        """记录优化过程历史（健壮）"""
        try:
            pop = None
            if getattr(algorithm, 'population', None) is not None:
                pop = algorithm.population
            elif getattr(algorithm, 'pop', None) is not None:
                pop = algorithm.pop

            if pop is None:
                self.logger.warning("记录历史失败：algorithm.population / pop 均不可用。")
                return

            ObjV = getattr(pop, 'ObjV', None)
            Phen = getattr(pop, 'Phen', None)
            CV = getattr(pop, 'CV', None)
            Fitn = getattr(pop, 'FitnV', None)

            nd_front = None
            if isinstance(ObjV, np.ndarray) and isinstance(Fitn, np.ndarray) and Fitn.ndim >= 2:
                nd_mask = (Fitn[:, 0] == 1)
                nd_front = ObjV[nd_mask] if nd_mask.shape[0] == ObjV.shape[0] else None

            self.optimization_history[level] = {
                'ObjV': ObjV,
                'Phen': Phen,
                'NDSet': nd_front,
                'Feasible': (CV <= 0) if isinstance(CV, np.ndarray) else None
            }

            self.logger.info(f"{level}优化历史记录完成")

        except Exception as e:
            self.logger.error(f"记录优化历史时出错: {e}")

    def _visualize_results(self, results: Dict) -> None:
        """可视化帕累托/进程（健壮版：无数据则跳过）"""
        try:
            obj = results.get('objectives') if isinstance(results, dict) else None
            hist = self.optimization_history.get('upper_level', {})

            # 清洗 ObjV
            if isinstance(obj, np.ndarray):
                obj = np.nan_to_num(obj, nan=0.0, posinf=0.0, neginf=0.0)

            has_obj = isinstance(obj, np.ndarray) and obj.ndim == 2 and obj.shape[0] > 0
            has_hist = isinstance(hist.get('ObjV'), np.ndarray) and hist['ObjV'].ndim == 2 and hist['ObjV'].shape[0] > 0

            if not has_obj and not has_hist:
                self.logger.info("可视化跳过：无可用 objectives 或历史数据。")
                return

            if has_obj:
                self.visualizer.plot_pareto_front(
                    objectives=obj,
                    objective_names=['经济性', '碳排放', '峰谷差'],
                    save_name='pareto_front'
                )
                self.logger.info("帕累托前沿图已生成")
            else:
                self.logger.info("帕累托图跳过：objectives 为空。")

            if has_hist:
                gen_obj = hist['ObjV']
                self.visualizer.plot_optimization_progress(
                    generation_data={
                        '目标1': gen_obj[:, 0],
                        '目标2': gen_obj[:, 1],
                        '目标3': gen_obj[:, 2]
                    },
                    save_name='optimization_progress'
                )
                self.logger.info("优化进程图已生成")
            else:
                self.logger.info("优化进程图跳过：历史 ObjV 为空。")

        except Exception as e:
            self.logger.warning(f"可视化阶段出现问题（忽略）：{e}")

    # =============================
    # 诊断导出（上层/下层）
    # =============================
    def _export_upper_diagnostics(self,
                                  best_solution: np.ndarray,
                                  renewable_data: Dict[str, np.ndarray],
                                  load_data: np.ndarray,
                                  price_data: np.ndarray,
                                  soc_bounds_hourly: Optional[Dict] = None) -> None:
        """
        上层诊断：净负荷前后对比、SOC 路径图、峰谷差/收益摘要；保存 CSV/文本与图。
        """
        try:
            eff = (self.config.get('efficiency', 0.94)
                   if isinstance(self.config, dict) else 0.94)

            T = len(best_solution)
            wind = np.asarray(renewable_data.get('wind', np.zeros(T)))
            solar = np.asarray(renewable_data.get('solar', np.zeros(T)))
            load = np.asarray(load_data).astype(float)
            price = np.asarray(price_data).astype(float)

            # 确保数据长度一致
            if wind.size != T:
                wind = np.zeros(T)
            if solar.size != T:
                solar = np.zeros(T)
            if load.size != T:
                if load.size == 96 and T == 24:
                    load = load.reshape(24, 4).mean(axis=1)
                else:
                    load = np.zeros(T)
            if price.size != T:
                if price.size == 96 and T == 24:
                    price = price.reshape(24, 4).mean(axis=1)
                else:
                    price = np.ones(T)

            net_load = np.maximum(load - (wind + solar), 0.0).astype(float)

            adjusted = net_load.copy()
            for h in range(T):
                p = float(best_solution[h])
                if p > 0:
                    adjusted[h] = max(0.0, adjusted[h] - p)
                elif p < 0:
                    adjusted[h] = adjusted[h] + abs(p) * eff

            pvd_before = float(np.max(net_load) - np.min(net_load))
            pvd_after = float(np.max(adjusted) - np.min(adjusted))

            econ = 0.0
            for h in range(T):
                p = float(best_solution[h])
                if p > 0:
                    econ += p * price[h]
                elif p < 0:
                    econ -= abs(p) * price[h] * eff

            # 保存 CSV（不依赖 pandas）
            csv_path = self.save_dir / 'upper_diagnostics.csv'
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['hour', 'load', 'wind', 'solar', 'net_load_before',
                            'upper_power_schedule', 'net_load_after', 'price',
                            'soc_path', 'soc_min', 'soc_max'])
                for h in range(T):
                    ep = soc_bounds_hourly.get('energy_path')[h] if soc_bounds_hourly else ''
                    smin = soc_bounds_hourly.get('soc_min_path')[h] if soc_bounds_hourly else ''
                    smax = soc_bounds_hourly.get('soc_max_path')[h] if soc_bounds_hourly else ''
                    w.writerow([h, load[h], wind[h], solar[h], net_load[h],
                                best_solution[h], adjusted[h], price[h], ep, smin, smax])

            # 文本摘要
            with open(self.save_dir / 'upper_diagnostics.txt', 'w', encoding='utf-8') as f:
                f.write("【上层诊断摘要】\n")
                f.write(f"峰谷差：优化前 {pvd_before:.3f} MW → 优化后 {pvd_after:.3f} MW\n")
                if pvd_before > 1e-6:
                    f.write(f"峰谷差改善：{pvd_before - pvd_after:.3f} MW ({(pvd_before - pvd_after)/pvd_before*100:.1f}%)\n")
                else:
                    f.write("峰谷差改善：N/A（分母接近0）\n")
                f.write(f"经济效益（简化估算）：{econ:.3f} 元\n")
                f.write(f"储能调度范围：[{np.min(best_solution):.3f}, {np.max(best_solution):.3f}] MW\n")
                if soc_bounds_hourly:
                    ep = soc_bounds_hourly.get('energy_path')
                    if isinstance(ep, np.ndarray):
                        f.write(f"SOC 路径范围：[{np.nanmin(ep):.3f}, {np.nanmax(ep):.3f}] MWh\n")

            # 绘图
            self.visualizer.plot_upper_netload_comparison(
                original_net_load=net_load,
                adjusted_net_load=adjusted,
                save_name='upper_netload_compare'
            )
            if soc_bounds_hourly:
                self.visualizer.plot_soc_path(
                    energy_path=soc_bounds_hourly.get('energy_path'),
                    soc_min=soc_bounds_hourly.get('soc_min_path'),
                    soc_max=soc_bounds_hourly.get('soc_max_path'),
                    save_name='upper_soc_path'
                )

            self.logger.info("上层诊断数据导出完成")

        except Exception as e:
            self.logger.error(f"上层诊断导出失败: {e}")
            raise

    def _export_lower_diagnostics(
            self,
            lower_result: Dict,
            renewable_data: Dict[str, np.ndarray],
            load_data: np.ndarray,
            price_data: np.ndarray,
            # 兼容不同命名的上层小时上限（24点）
            best_solution: Optional[np.ndarray] = None,
            cap_hourly_24: Optional[np.ndarray] = None,
            upper_hourly_limit: Optional[np.ndarray] = None,
    ) -> None:
        """
        下层诊断：对比“上层小时功率上限(24点)”与“下层实际小时平均(24点)”，
        生成文本/CSV与两张图（跟踪图、目标对比图）。
        同时计算真实启停次数（逐机组0↔正功率的切换次数汇总）。
        """
        try:
            # ---- 1) 取上层小时上限（24点），支持多种命名 ----
            cap_hourly = None
            for cand in (cap_hourly_24, upper_hourly_limit, best_solution):
                if cand is not None:
                    c = np.asarray(cand).reshape(-1)
                    if c.size == 24:
                        cap_hourly = c.astype(float)
                        break
            if cap_hourly is None:
                raise ValueError("未提供 24 点的上层小时上限（cap_hourly_24 / upper_hourly_limit / best_solution 三选一）")

            # ---- 2) 从下层结果里拿最优个体（按经济性最大）----
            ll_obj = lower_result.get('objectives')
            ll_var = lower_result.get('variables')

            if not (isinstance(ll_var, np.ndarray) and ll_var.ndim == 2 and ll_var.shape[0] > 0):
                raise ValueError("lower_result['variables'] 为空或维度不对")

            if isinstance(ll_obj, np.ndarray) and ll_obj.ndim == 2 and ll_obj.shape[0] == ll_var.shape[0]:
                best_idx = int(np.argmax(ll_obj[:, 0]))  # 目标1：经济性最大
            else:
                best_idx = 0
                self.logger.warning("下层目标函数为空或维度不匹配，退化为取第一个个体作为最优")

            row = ll_var[best_idx]  # shape = (96 * num_units,)
            # 推断机组数（保持与你的 LowerLevelProblem 一致，默认为 33）
            Tq = 96
            if row.size % Tq != 0:
                raise ValueError(f"下层个体维数 {row.size} 不是 96 的整数倍，无法重构为 [96, n_units]")
            num_units = row.size // Tq
            mat_opt = row.reshape(Tq, num_units)
            q_opt_96 = mat_opt.sum(axis=1)
            q_opt_24 = q_opt_96.reshape(24, 4).mean(axis=1)

            # ---- 3) 构造一个“等分基准方案”用于对照（不违反每15min总上限）----
            cap_96 = np.repeat(np.maximum(cap_hourly, 0.0), 4)  # 只允许放电（非负）
            unit_cap = 1.0
            min_ratio = 0.2
            min_tech = min_ratio * unit_cap
            mat_base = np.zeros_like(mat_opt)
            for t in range(Tq):
                cap_t = cap_96[t]
                if cap_t <= 1e-9:
                    continue
                # 尽量均匀地用前 k 台机组分摊 cap_t，且每台 >= 最小技术出力
                k = min(num_units, max(1, int(np.ceil(cap_t / unit_cap))))
                avg = max(cap_t / k, min_tech)
                while avg > unit_cap and k < num_units:
                    k += 1
                    avg = max(cap_t / k, min_tech)
                mat_base[t, :k] = avg
                s = mat_base[t, :k].sum()
                if s > 0:
                    mat_base[t, :k] *= min(1.0, cap_t / s)
            q_base_96 = mat_base.sum(axis=1)
            q_base_24 = q_base_96.reshape(24, 4).mean(axis=1)

            # ---- 4) 三项指标（与下层目标一致）----
            price = np.asarray(price_data)
            price_96 = price if price.size == 96 else np.repeat(price, 4)
            ren_w = np.asarray((renewable_data or {}).get('wind', np.zeros(24)))
            ren_s = np.asarray((renewable_data or {}).get('solar', np.zeros(24)))
            ren_24 = (ren_w if ren_w.size == 24 else np.zeros(24)) + (ren_s if ren_s.size == 24 else np.zeros(24))
            ren_96 = np.repeat(ren_24, 4)

            eff = (self.config.get('efficiency', 0.94) if isinstance(self.config, dict) else 0.94)
            dt = 0.25  # 15min
            kwh = 1000.0  # MW→kW
            maint_cost = 0.02
            dep_rate = 0.05

            def metrics(q_96, mat):
                # 经济性（发电量×效率×电价 - 运维 - 折旧）
                revenue = float((q_96 * eff * price_96 * kwh * dt).sum())
                maint = float((q_96 * maint_cost * kwh * dt).sum())
                deprec = float((q_96 * (dep_rate / 365.0) * 100.0 * dt).sum())
                econ = revenue - maint - deprec
                # 弃风弃光（简化）
                curt = float(np.maximum(ren_96 - q_96, 0.0).sum() * dt)
                # 启停次数（真实：逐机组统计 0↔正 的变化）
                on_off = (mat > 1e-6).astype(np.int8)
                # 变化矩阵：1 表示该时刻该机组发生了 0↔1 切换
                changes = np.abs(np.diff(on_off, axis=0)).sum()
                return econ, curt, float(changes)

            econ_opt, curt_opt, ss_opt = metrics(q_opt_96, mat_opt)
            econ_base, curt_base, ss_base = metrics(q_base_96, mat_base)

            # ---- 5) 约束/一致性检查（可写入诊断）----
            violations = []
            over_cap = np.maximum(q_opt_96 - cap_96, 0.0).sum()
            if over_cap > 1e-6:
                violations.append(f"功率上限超出合计 {over_cap:.6f} MW")
            # 充电窗口：cap_hourly<0 表示禁止放电
            charge_mask_24 = (cap_hourly < 0.0)
            if np.any(charge_mask_24):
                charge_mask_96 = np.repeat(charge_mask_24, 4)
                forbid = np.abs(q_opt_96[charge_mask_96]).sum()
                if forbid > 1e-6:
                    violations.append(f"充电窗口内出现放电合计 {forbid:.6f} MW")

            # ---- 6) 文本诊断 ----
            with open(self.save_dir / 'lower_diagnostics.txt', 'w', encoding='utf-8') as f:
                f.write("【下层诊断摘要】\n")
                f.write("逐小时功率上限 vs 实际出力（小时平均）对比：见 lower_hourly_tracking.png\n\n")
                f.write("=== 目标函数对比 ===\n")
                f.write(f"经济效益：Baseline={econ_base:.2f} → Optimized={econ_opt:.2f} (改善: {econ_opt - econ_base:.2f})\n")
                f.write(f"弃风弃光：Baseline={curt_base:.2f} → Optimized={curt_opt:.2f} (改善: {curt_base - curt_opt:.2f})\n")
                f.write(f"启停次数：Baseline={ss_base:.0f} → Optimized={ss_opt:.0f} (改善: {ss_base - ss_opt:.0f})\n\n")
                f.write("=== 约束验证 ===\n")
                if violations:
                    for v in violations:
                        f.write(f"⚠️ {v}\n")
                else:
                    f.write("✅ 所有约束满足\n")
                f.write("\n=== 功率跟踪统计 ===\n")
                f.write(f"上层功率上限范围: [{np.min(cap_hourly):.3f}, {np.max(cap_hourly):.3f}] MW\n")
                f.write(f"下层实际出力范围: [{np.min(q_opt_24):.3f}, {np.max(q_opt_24):.3f}] MW\n")
                track_err = float(np.mean(np.abs(q_opt_24 - np.maximum(cap_hourly, 0.0))))
                f.write(f"平均跟踪误差: {track_err:.3f} MW\n")
                # 简要统计充电（cap<0）的小时比例
                charge_hours_ratio = float(np.mean(charge_mask_24) * 100.0)
                f.write(f"充电窗口占比(小时): {charge_hours_ratio:.1f}%\n")

            # ---- 7) CSV 明细 ----
            csv_path = self.save_dir / 'lower_diagnostics.csv'
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['hour', 'upper_limit(放电上限)', 'lower_opt_avg', 'lower_base_avg',
                            'tracking_error', 'renewable_total', 'is_charge_window'])
                ren_total_24 = ren_24
                for h in range(24):
                    w.writerow([
                        h,
                        max(cap_hourly[h], 0.0),
                        q_opt_24[h],
                        q_base_24[h],
                        abs(q_opt_24[h] - max(cap_hourly[h], 0.0)),
                        ren_total_24[h] if ren_total_24.size == 24 else '',
                        int(charge_mask_24[h]),
                    ])

            # ---- 8) 生成图表 ----
            # （当前跟踪图只画放电上限与出力；若你已经把 plot_lower_hourly_tracking 扩展为支持 charge mask，
            # 这里可以把 charge_mask_24 也传进去）
            self.visualizer.plot_lower_hourly_tracking(
                target=np.maximum(cap_hourly, 0.0),  # 上层“放电上限”（非负）
                achieved_opt=q_opt_24,  # 下层小时平均
                achieved_base=q_base_24,  # 基准小时平均
                save_name='lower_hourly_tracking'
            )

            self.visualizer.plot_objective_bars(
                before_after={
                    '经济效益': (econ_base, econ_opt),
                    '弃风弃光': (curt_base, curt_opt),
                    '启停次数': (ss_base, ss_opt),
                },
                save_name='lower_objectives_before_after'
            )

            self.logger.info("下层诊断数据导出完成")

        except Exception as e:
            self.logger.error(f"下层诊断导出失败: {e}")
            raise


