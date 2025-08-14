# -*- coding: utf-8 -*-
"""
Visualization helpers (robust Chinese font handling).
"""

from pathlib import Path
import logging
from typing import Dict, List, Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager, findfont

# 服务器/无界面环境后端
matplotlib.use('Agg')


class ResultVisualizer:
    """结果可视化工具类"""

    def __init__(self, save_dir: Path):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)

        # ---- 1) 可靠的中文字体选择/加载 ----
        self.cn_font_name, self.cn_font_prop = self._init_chinese_font()

        # ---- 2) 一些通用绘图风格 ----
        plt.style.use('default')
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['font.size'] = 11
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        plt.rcParams['axes.unicode_minus'] = False  # 负号不乱码

    # -----------------------------
    # 字体处理
    # -----------------------------
    def _init_chinese_font(self):
        """
        自动选择可用的中文字体；若系统无中文字体，尝试加载工程内 fonts/ 里的字体文件。
        返回: (font_name, FontProperties)
        """
        candidates = [
            "Microsoft YaHei",       # Windows 常见
            "SimHei",                # Windows 常见
            "Noto Sans CJK SC",      # Noto 思源黑体（全称）
            "Noto Sans SC",          # Noto 简称
            "Source Han Sans SC",    # 思源黑体
            "WenQuanYi Micro Hei",   # Linux 常见
            "PingFang SC",           # macOS
            "Hiragino Sans GB",      # macOS
            "Arial Unicode MS",      # 一体化字体（不总是有）
        ]

        # 先在系统字体中查找
        for name in candidates:
            try:
                # 使用 FontProperties 作为 findfont 参数，更稳健
                fp = FontProperties(family=name)
                path = findfont(fp, fallback_to_default=False)
                if path and Path(path).is_file():
                    plt.rcParams['font.family'] = ['sans-serif']
                    plt.rcParams['font.sans-serif'] = [name]
                    self.logger.info(f"已启用系统中文字体: {name}")
                    return name, FontProperties(fname=path)
            except Exception:
                pass

        # 尝试在工程内加载（把字体放到 src/utils/fonts/ 下即可）
        local_dirs = [
            Path(__file__).resolve().parent / "fonts",
            Path.cwd() / "fonts",
            Path.cwd() / "assets" / "fonts",
        ]
        local_files = [
            "NotoSansSC-Regular.otf",
            "NotoSansCJKsc-Regular.otf",
            "SourceHanSansSC-Regular.otf",
            "MSYH.TTC",         # 微软雅黑
            "simhei.ttf",       # 黑体
            "simsun.ttc",       # 宋体
        ]
        for d in local_dirs:
            for fn in local_files:
                fp = d / fn
                if fp.is_file():
                    try:
                        fontManager.addfont(str(fp))
                        prop = FontProperties(fname=str(fp))
                        # get_name 能拿到系统注册后的族名
                        name = prop.get_name()
                        plt.rcParams['font.family'] = ['sans-serif']
                        plt.rcParams['font.sans-serif'] = [name]
                        self.logger.info(f"已加载工程内中文字体: {name} ({fp})")
                        return name, prop
                    except Exception as e:
                        self.logger.warning(f"加载本地字体失败 {fp}: {e}")

        # 实在找不到：继续用默认 sans-serif，但提示用户安装中文字体
        self.logger.warning(
            "未找到中文字体，图中中文可能显示为方框。"
            "可将中文字体(如 NotoSansSC-Regular.otf)放到 src/utils/fonts/ 后重试。"
        )
        return "sans-serif", FontProperties()

    # -----------------------------
    # 工具
    # -----------------------------
    def _safe_save_figure(self, save_name: str, dpi: int = 300) -> None:
        try:
            save_path = self.save_dir / f"{save_name}.png"
            # 给标题/图例留一点顶部空白，减少重叠几率
            plt.tight_layout(rect=[0, 0, 1, 0.97])
            plt.savefig(
                save_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none"
            )
            self.logger.info(f"图表已保存: {save_path}")
        except Exception as e:
            self.logger.error(f"保存图表失败 {save_name}: {e}")
        finally:
            plt.close()

    # -----------------------------
    # 帕累托 & 进程
    # -----------------------------
    def plot_pareto_front(self, objectives: np.ndarray,
                          objective_names: Optional[List[str]] = None,
                          save_name: str = "pareto_front") -> None:
        if objectives is None or not hasattr(objectives, "shape") or objectives.ndim != 2 or objectives.shape[0] == 0:
            self.logger.warning("目标函数数据无效，跳过帕累托前沿图")
            return

        if not objective_names or len(objective_names) < 2:
            objective_names = [f"目标{i + 1}" for i in range(objectives.shape[1])]

        try:
            x = objectives[:, 0]
            y = objectives[:, 1]
            plt.figure(figsize=(8, 6))
            scatter = plt.scatter(
                x, y, c=range(len(x)), cmap="viridis", alpha=0.8, s=28,
                edgecolors="black", linewidths=0.4
            )
            plt.xlabel(objective_names[0], fontproperties=self.cn_font_prop, fontsize=12)
            plt.ylabel(objective_names[1], fontproperties=self.cn_font_prop, fontsize=12)
            plt.title("帕累托前沿（二维投影）", fontproperties=self.cn_font_prop, fontsize=14, fontweight="bold")
            cb = plt.colorbar(scatter)
            cb.set_label("解的序号", fontproperties=self.cn_font_prop)
            plt.text(
                0.02, 0.98, f"解的数量: {len(x)}",
                transform=plt.gca().transAxes, fontsize=10,
                verticalalignment="top",
                fontproperties=self.cn_font_prop,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85)
            )
            self._safe_save_figure(save_name)
        except Exception as e:
            self.logger.error(f"绘制帕累托前沿图失败: {e}")

    def plot_optimization_progress(self, generation_data: Dict[str, np.ndarray],
                                   save_name: str = "optimization_progress") -> None:
        if not isinstance(generation_data, dict) or len(generation_data) == 0:
            self.logger.warning("优化进程数据无效，跳过优化进程图")
            return
        try:
            plt.figure(figsize=(10, 6))
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
            for i, (name, values) in enumerate(generation_data.items()):
                v = np.asarray(values)
                if v.size == 0:
                    continue
                plt.plot(v, label=name, linewidth=2, color=colors[i % len(colors)], marker="o", markersize=3)
            plt.xlabel("个体序号/世代", fontproperties=self.cn_font_prop, fontsize=12)
            plt.ylabel("目标函数值", fontproperties=self.cn_font_prop, fontsize=12)
            plt.title("优化进程", fontproperties=self.cn_font_prop, fontsize=14, fontweight="bold")
            plt.legend(prop=self.cn_font_prop, loc="best")
            plt.grid(True, alpha=0.3)
            self._safe_save_figure(save_name)
        except Exception as e:
            self.logger.error(f"绘制优化进程图失败: {e}")

    # -----------------------------
    # 上层诊断
    # -----------------------------
    def plot_upper_netload_comparison(self, original_net_load: np.ndarray,
                                      adjusted_net_load: np.ndarray,
                                      save_name: str = "upper_netload_compare") -> None:
        if original_net_load is None or adjusted_net_load is None:
            self.logger.warning("净负荷数据无效，跳过净负荷对比图")
            return
        try:
            a = np.asarray(original_net_load)
            b = np.asarray(adjusted_net_load)
            if a.size == 0 or b.size == 0:
                self.logger.warning("净负荷数据为空，跳过净负荷对比图")
                return
            n = min(a.size, b.size)
            a, b = a[:n], b[:n]
            x = np.arange(n)

            plt.figure(figsize=(12, 6))
            plt.plot(x, a, label="净负荷（优化前）", linewidth=2.5, color="#d62728", marker="o", markersize=4)
            plt.plot(x, b, label="净负荷（优化后）", linewidth=2.5, color="#2ca02c", marker="s",
                     markersize=4, linestyle="--")
            plt.fill_between(x, a, b, where=(a >= b), alpha=0.25, color="green", label="负荷削减区域")
            plt.fill_between(x, a, b, where=(a < b), alpha=0.25, color="red", label="负荷增加区域")

            plt.xlabel("时间 (小时)", fontproperties=self.cn_font_prop, fontsize=12)
            plt.ylabel("功率 (MW)", fontproperties=self.cn_font_prop, fontsize=12)
            plt.title("上层优化：净负荷曲线对比（峰谷差优化效果）",
                      fontproperties=self.cn_font_prop, fontsize=14, fontweight="bold")
            plt.legend(prop=self.cn_font_prop, loc="best")

            pvd_before = float(np.max(a) - np.min(a))
            pvd_after = float(np.max(b) - np.min(b))
            improvement = pvd_before - pvd_after
            improvement_pct = (improvement / pvd_before * 100) if pvd_before > 0 else 0.0
            stats = (f"峰谷差改善: {improvement:.2f} MW ({improvement_pct:.1f}%)\n"
                     f"优化前峰谷差: {pvd_before:.2f} MW\n"
                     f"优化后峰谷差: {pvd_after:.2f} MW")
            plt.text(0.02, 0.98, stats, transform=plt.gca().transAxes, fontsize=10,
                     verticalalignment="top", fontproperties=self.cn_font_prop,
                     bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.85))
            self._safe_save_figure(save_name)
        except Exception as e:
            self.logger.error(f"绘制净负荷对比图失败: {e}")

    def plot_soc_path(self, energy_path: np.ndarray, soc_min: np.ndarray, soc_max: np.ndarray,
                      save_name: str = "upper_soc_path") -> None:
        if energy_path is None or soc_min is None or soc_max is None:
            self.logger.warning("SOC数据无效，跳过SOC路径图")
            return
        try:
            ep = np.asarray(energy_path)
            smin = np.asarray(soc_min)
            smax = np.asarray(soc_max)
            if ep.size == 0:
                self.logger.warning("SOC路径数据为空，跳过SOC路径图")
                return
            x = np.arange(ep.size)

            plt.figure(figsize=(12, 6))
            plt.fill_between(x, smin, smax, alpha=0.22, color="gray", label="SOC运行区间")
            plt.plot(x, ep, label="SOC实际轨迹", linewidth=3, color="#1f77b4", marker="o", markersize=4)
            plt.plot(x, smin, label="SOC下界", linewidth=2, color="red", linestyle=":")
            plt.plot(x, smax, label="SOC上界", linewidth=2, color="red", linestyle=":")

            plt.xlabel("时间 (小时)", fontproperties=self.cn_font_prop, fontsize=12)
            plt.ylabel("储能容量 (MWh)", fontproperties=self.cn_font_prop, fontsize=12)
            plt.title("上层优化：储能SOC状态轨迹",
                      fontproperties=self.cn_font_prop, fontsize=14, fontweight="bold")
            plt.legend(prop=self.cn_font_prop, loc="best")

            use = (np.max(ep) - np.min(ep)) / max((smax[0] - smin[0]), 1e-9) * 100.0
            stats = (f"SOC利用率: {use:.1f}%\n"
                     f"SOC范围: [{np.min(ep):.1f}, {np.max(ep):.1f}] MWh\n"
                     f"容量边界: [{smin[0]:.1f}, {smax[0]:.1f}] MWh")
            plt.text(0.02, 0.98, stats, transform=plt.gca().transAxes, fontsize=10,
                     verticalalignment="top", fontproperties=self.cn_font_prop,
                     bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.85))
            self._safe_save_figure(save_name)
        except Exception as e:
            self.logger.error(f"绘制SOC路径图失败: {e}")

    # -----------------------------
    # 下层诊断
    # -----------------------------
    def plot_lower_hourly_tracking(
            self,
            target: np.ndarray,
            achieved_opt: np.ndarray,
            achieved_base: Optional[np.ndarray] = None,
            charge_mask_hourly: Optional[np.ndarray] = None,  # True=充电窗口(禁止出力)
            save_name: str = "lower_hourly_tracking"
    ) -> None:
        """
        下层小时功率跟踪图：
        - 红色 step：上层给的“放电上限”（小时级）
        - 绿色虚线：下层优化后小时平均出力
        - 橙色点划线：基准方案小时平均出力（可选）
        - 粉色半透明：放电可用功率区间
        - 蓝灰色背景：充电窗口（上层<0，禁止出力）
        右上角指标：平均/最大跟踪误差、放电窗口的功率利用率、合规率
        """
        if target is None or achieved_opt is None:
            self.logger.warning("功率跟踪数据无效，跳过功率跟踪图")
            return
        try:
            import numpy as np
            import matplotlib.pyplot as plt

            tgt = np.asarray(target, float).reshape(-1)
            opt = np.asarray(achieved_opt, float).reshape(-1)
            n = int(min(tgt.size, opt.size))
            tgt, opt = tgt[:n], opt[:n]
            base = None
            if achieved_base is not None:
                base = np.asarray(achieved_base, float).reshape(-1)[:n]

            # 充电窗口（小时级布尔）
            if charge_mask_hourly is not None:
                cm = np.asarray(charge_mask_hourly, bool).reshape(-1)[:n]
            else:
                cm = np.zeros(n, dtype=bool)  # 默认无充电窗口

            x = np.arange(n)
            plt.figure(figsize=(14, 7))

            ax = plt.gca()

            # --- 先画充电窗口底色（在最底层） ---
            for h in range(n):
                if cm[h]:
                    ax.axvspan(h - 0.5, h + 0.5, color="#7fa6d6", alpha=0.15, zorder=0)
            # 图例用虚拟补丁
            from matplotlib.patches import Patch
            legend_patches = [Patch(facecolor="#7fa6d6", alpha=0.15, label="充电窗口（禁止出力）")]

            # --- 放电窗口可用功率区间 ---
            ax.fill_between(x, 0, tgt, where=(tgt > 0), step="mid",
                            alpha=0.12, color="red", label="可用功率区间", zorder=1)

            # --- 功率曲线 ---
            ax.step(x, tgt, where="mid", label="上层功率上限",
                    linewidth=2.5, color="#d62728", alpha=0.9, zorder=3)
            ax.step(x, opt, where="mid", label="下层实际出力（优化）",
                    linewidth=2.2, color="#2ca02c", linestyle="--", marker="o", markersize=3.5, zorder=4)
            if base is not None:
                ax.step(x, base, where="mid", label="下层实际出力（基准）",
                        linewidth=1.8, color="#ff7f0e", linestyle=":", marker="s", markersize=3, zorder=3)

            # --- 统计指标（仅在放电窗口统计利用率/误差；合规率含充电窗口） ---
            discharge_mask = (tgt > 1e-9) & (~cm)
            if np.any(discharge_mask):
                err = np.abs(opt[discharge_mask] - tgt[discharge_mask])
                mean_err = float(np.mean(err))
                max_err = float(np.max(err))
                util = float(np.mean(opt[discharge_mask] / np.maximum(tgt[discharge_mask], 1e-9)) * 100.0)
            else:
                mean_err = 0.0
                max_err = 0.0
                util = 0.0

            # 合规：放电窗口要求 opt<=tgt+tol；充电窗口要求 opt≈0
            tol = 1e-6
            ok_discharge = np.ones(n, dtype=bool)
            ok_discharge[discharge_mask] = opt[discharge_mask] <= tgt[discharge_mask] + tol
            ok_charge = np.ones(n, dtype=bool)
            if np.any(cm):
                ok_charge[cm] = np.abs(opt[cm]) <= tol
            compliance = float(np.mean(ok_discharge & ok_charge) * 100.0)

            # 文本框
            stats = (
                f"平均跟踪误差: {mean_err:.3f} MW\n"
                f"最大跟踪误差: {max_err:.3f} MW\n"
                f"功率利用率(放电窗口): {util:.1f}%\n"
                f"跟踪合规率: {compliance:.1f}%"
            )
            ax.text(0.985, 0.04, stats, transform=ax.transAxes, fontsize=10,
                    ha="right", va="bottom", fontproperties=self.cn_font_prop,
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#2c3e50"))

            ax.set_xlabel("时间 (小时)", fontproperties=self.cn_font_prop, fontsize=12)
            ax.set_ylabel("功率 (MW)", fontproperties=self.cn_font_prop, fontsize=12)
            ax.set_title("下层优化：逐小时功率跟踪效果", fontproperties=self.cn_font_prop, fontsize=14, fontweight="bold")

            # 合并图例（把充电窗口补丁加入）
            leg = ax.legend(handles=legend_patches + ax.get_legend_handles_labels()[0],
                            prop=self.cn_font_prop, loc="upper left")
            leg.set_zorder(10)

            ax.grid(True, alpha=0.3)
            self._safe_save_figure(save_name)
        except Exception as e:
            self.logger.error(f"绘制功率跟踪图失败: {e}")

    def plot_objective_bars(self, before_after: Dict[str, tuple],
                            save_name: str = "lower_objectives_before_after") -> None:
        if not isinstance(before_after, dict) or len(before_after) == 0:
            self.logger.warning("目标对比数据无效，跳过目标对比图")
            return
        try:
            labels = list(before_after.keys())
            before_vals = [before_after[k][0] for k in labels]
            after_vals = [before_after[k][1] for k in labels]
            improvements = [after_vals[i] - before_vals[i] for i in range(len(labels))]

            x = np.arange(len(labels))
            width = 0.35
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

            bars1 = ax1.bar(x - width / 2, before_vals, width, label="优化前",
                            color="#ff7f0e", alpha=0.85, edgecolor="black")
            bars2 = ax1.bar(x + width / 2, after_vals, width, label="优化后",
                            color="#2ca02c", alpha=0.85, edgecolor="black")

            ax1.set_xlabel("目标函数", fontproperties=self.cn_font_prop, fontsize=12)
            ax1.set_ylabel("目标值", fontproperties=self.cn_font_prop, fontsize=12)
            ax1.set_title("下层优化：目标函数优化前后对比",
                          fontproperties=self.cn_font_prop, fontsize=14, fontweight="bold")
            ax1.set_xticks(x)
            ax1.set_xticklabels(labels, fontproperties=self.cn_font_prop)
            # 为了避免与右侧子图的图注可能重叠，这里图注固定在左上角
            ax1.legend(prop=self.cn_font_prop, loc="upper left")
            ax1.grid(True, alpha=0.3)

            for bar in bars1:
                h = bar.get_height()
                ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points",
                             ha="center", va="bottom", fontsize=9, fontproperties=self.cn_font_prop)
            for bar in bars2:
                h = bar.get_height()
                ax1.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points",
                             ha="center", va="bottom", fontsize=9, fontproperties=self.cn_font_prop)

            colors = ["green" if imp >= 0 else "red" for imp in improvements]
            bars3 = ax2.bar(x, improvements, color=colors, alpha=0.8, edgecolor="black")
            ax2.set_xlabel("目标函数", fontproperties=self.cn_font_prop, fontsize=12)
            ax2.set_ylabel("改善值(正=变好)", fontproperties=self.cn_font_prop, fontsize=12)
            ax2.set_title("目标函数改善幅度", fontproperties=self.cn_font_prop, fontsize=14, fontweight="bold")
            ax2.set_xticks(x)
            ax2.set_xticklabels(labels, fontproperties=self.cn_font_prop)
            ax2.axhline(y=0, color="black", linestyle="-", alpha=0.3)
            ax2.grid(True, alpha=0.3)

            for i, bar in enumerate(bars3):
                h = bar.get_height()
                ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3 if h >= 0 else -15), textcoords="offset points",
                             ha="center", va="bottom" if h >= 0 else "top",
                             fontsize=9, fontproperties=self.cn_font_prop)

            plt.tight_layout(rect=[0, 0, 1, 0.97])
            self._safe_save_figure(save_name)
        except Exception as e:
            self.logger.error(f"绘制目标对比图失败: {e}")

    # -----------------------------
    # 摘要报告（去掉 monospace）
    # -----------------------------
    def generate_summary_report(self, results: Dict,
                                save_name: str = "optimization_summary") -> None:
        try:
            fig = plt.figure(figsize=(16, 10))
            summary_text = "双层优化结果摘要报告\n" + "=" * 50 + "\n\n"

            if "upper_level" in results:
                upper = results["upper_level"]
                summary_text += "上层优化结果:\n"
                obj = upper.get("final_objectives")
                if obj is not None and hasattr(obj, "shape") and obj.size > 0:
                    summary_text += f"  经济效益: {obj[0][0]:.3f}\n"
                    if obj.shape[1] > 1:
                        summary_text += f"  碳排放: {obj[0][1]:.3f}\n"
                    if obj.shape[1] > 2:
                        summary_text += f"  峰谷差: {obj[0][2]:.3f}\n"
                summary_text += f"  帕累托解数量: {upper.get('pareto_size', 'N/A')}\n\n"

            if "lower_level" in results:
                lower = results["lower_level"]
                summary_text += "下层优化结果:\n"
                obj = lower.get("final_objectives")
                if obj is not None and hasattr(obj, "shape") and obj.size > 0:
                    summary_text += f"  经济效益: {obj[0][0]:.3f}\n"
                    if obj.shape[1] > 1:
                        summary_text += f"  弃风弃光: {obj[0][1]:.3f}\n"
                    if obj.shape[1] > 2:
                        summary_text += f"  启停次数: {obj[0][2]:.3f}\n"
                summary_text += f"  帕累托解数量: {lower.get('pareto_size', 'N/A')}\n"

            plt.text(
                0.08, 0.5, summary_text, fontsize=12,
                verticalalignment="center", transform=fig.transFigure,
                fontproperties=self.cn_font_prop,
                bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.85)
            )
            plt.axis("off")
            plt.title("优化结果摘要", fontproperties=self.cn_font_prop, fontsize=16, fontweight="bold", pad=20)
            self._safe_save_figure(save_name)
        except Exception as e:
            self.logger.error(f"生成摘要报告失败: {e}")

    def __del__(self):
        try:
            plt.close('all')
        except Exception:
            pass
