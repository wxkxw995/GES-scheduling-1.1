# -*- coding: utf-8 -*-
"""
Data Preprocessing Module
Current Time: 2025-08-07 08:03:31
Author: wxk
"""

import numpy as np
from typing import Dict, Tuple
from scipy import interpolate
from config.system_params import SystemConfig


class DataPreprocessor:
    """数据预处理类"""

    def __init__(self):
        """初始化数据预处理器"""
        self.config = SystemConfig

    def preprocess_renewable_data(self,
                                  raw_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        预处理可再生能源数据

        Args:
            raw_data: 原始可再生能源数据

        Returns:
            处理后的数据
        """
        processed_data = {}

        for source, data in raw_data.items():
            # 1. 异常值处理
            data = self._handle_outliers(data)

            # 2. 归一化
            data = self._normalize_power_data(data)

            # 3. 平滑处理
            data = self._smooth_data(data)

            processed_data[source] = data

        return processed_data

    def preprocess_load_data(self, raw_data: np.ndarray) -> np.ndarray:
        """
        预处理负荷数据

        Args:
            raw_data: 原始负荷数据

        Returns:
            处理后的数据
        """
        # 1. 异常值处理
        data = self._handle_outliers(raw_data)

        # 2. 归一化
        data = self._normalize_power_data(data)

        # 3. 平滑处理
        data = self._smooth_data(data)

        return data

    def preprocess_price_data(self, raw_data: np.ndarray) -> np.ndarray:
        """
        预处理电价数据

        Args:
            raw_data: 原始电价数据

        Returns:
            处理后的数据
        """
        # 1. 异常值处理
        data = self._handle_outliers(raw_data)

        # 2. 归一化
        data = self._normalize_price_data(data)

        return data

    def _handle_outliers(self, data: np.ndarray) -> np.ndarray:
        """
        处理异常值

        Args:
            data: 输入数据

        Returns:
            处理后的数据
        """
        # 使用IQR方法处理异常值
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # 将异常值替换为边界值
        data = np.clip(data, lower_bound, upper_bound)

        return data

    def _normalize_power_data(self, data: np.ndarray) -> np.ndarray:
        """
        归一化功率数据

        Args:
            data: 输入数据

        Returns:
            归一化后的数据
        """
        max_power = self.config.GES_PARAMS['max_power']
        return data / max_power

    def _normalize_price_data(self, data: np.ndarray) -> np.ndarray:
        """
        归一化电价数据

        Args:
            data: 输入数据

        Returns:
            归一化后的数据
        """
        price_mean = np.mean(data)
        price_std = np.std(data)
        return (data - price_mean) / price_std

    def _smooth_data(self, data: np.ndarray) -> np.ndarray:
        """
        平滑处理

        Args:
            data: 输入数据

        Returns:
            平滑后的数据
        """
        # 使用移动平均进行平滑
        window_size = 4  # 1小时窗口（15分钟间隔）
        weights = np.ones(window_size) / window_size
        smoothed_data = np.convolve(data, weights, mode='same')

        return smoothed_data

    def align_time_scales(self,
                          lower_data: np.ndarray,
                          upper_intervals: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        对齐上下层时间尺度

        Args:
            lower_data: 下层时间尺度数据
            upper_intervals: 上层时间间隔数

        Returns:
            上层和下层时间尺度的数据
        """
        # 下层到上层的聚合
        lower_intervals = len(lower_data)
        ratio = lower_intervals // upper_intervals

        upper_data = np.array([
            np.mean(lower_data[i:i + ratio])
            for i in range(0, lower_intervals, ratio)
        ])

        return upper_data, lower_data

    def sample_hourly_on_the_hour(self, data_96: np.ndarray, *, strict: bool = True) -> np.ndarray:
        """
        从 96 点/天（15min 间隔）的序列中抽取 24 个“整点”（每小时 00 分钟）的样本。
        假设 data_96[0] 对应 00:00，data_96[4] 对应 01:00，以此类推。

        Args:
            data_96: 长度应为 96 的一维数组（单位保持原始单位）
            strict: 若长度不是 96，是否直接报错；为 False 时做容错（尽量等间隔抽样）

        Returns:
            长度为 24 的一维数组（对应 00:00...23:00 的整点）
        """
        import numpy as np

        arr = np.asarray(data_96)
        if arr.ndim != 1:
            raise ValueError(f"sample_hourly_on_the_hour 期望 1D 数组，实际 {arr.ndim}D")
        if len(arr) != 96:
            if strict:
                raise ValueError(f"期望 96 点/天，实际 {len(arr)} 点；请检查数据时间粒度。")
            # 容错：按等间隔近似取 24 个点
            idx = np.linspace(0, len(arr) - 1, 24).round().astype(int)
            return arr[idx]
        return arr[::4]  # 0,4,8,...,92 —— 每小时“00 分”的点
