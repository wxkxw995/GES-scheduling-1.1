# -*- coding: utf-8 -*-
"""
Data Loading Module
Current Time: 2025-08-11 02:04:20
Author: kanghong625-prog
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
from config.system_params import SystemConfig


class DataLoader:
    """数据加载类"""

    def __init__(self, data_dir: Path):
        """
        初始化数据加载器

        Args:
            data_dir: 数据目录路径
        """
        self.data_dir = data_dir
        self.raw_dir = data_dir / 'raw'
        self.processed_dir = data_dir / 'processed'

    def load_renewable_data(self, date: str) -> Dict[str, np.ndarray]:
        """
        加载可再生能源数据

        Args:
            date: 日期，格式：YYYY-MM-DD

        Returns:
            包含风电和光伏出力的字典
        """
        try:
            # 读取原始CSV文件
            file_path = self.raw_dir / 'data.csv'
            data = pd.read_csv(file_path)

            # 将UTC时间戳转换为datetime对象
            data['utc_timestamp'] = pd.to_datetime(data['utc_timestamp'])

            # 选择目标日期的数据
            target_date = pd.to_datetime(date)
            daily_data = data[
                (data['utc_timestamp'].dt.date == target_date.date())
            ]

            # 验证数据完整性
            if len(daily_data) != 96:  # 检查是否有96个15分钟时间点
                raise ValueError(f"数据点数量不正确：期望96个点，实际{len(daily_data)}个点")

            return {
                'wind': daily_data['WIND'].values,
                'solar': daily_data['SOLAR'].values
            }

        except Exception as e:
            print(f"加载可再生能源数据失败: {str(e)}")
            raise

    def load_load_data(self, date: str) -> np.ndarray:
        """
        加载负荷数据

        Args:
            date: 日期，格式：YYYY-MM-DD

        Returns:
            负荷数据数组
        """
        try:
            # 读取原始CSV文件
            file_path = self.raw_dir / 'data.csv'
            data = pd.read_csv(file_path)

            # 将UTC时间戳转换为datetime对象
            data['utc_timestamp'] = pd.to_datetime(data['utc_timestamp'])

            # 选择目标日期的数据
            target_date = pd.to_datetime(date)
            daily_data = data[
                (data['utc_timestamp'].dt.date == target_date.date())
            ]

            # 验证数据完整性
            if len(daily_data) != 96:
                raise ValueError(f"数据点数量不正确：期望96个点，实际{len(daily_data)}个点")

            return daily_data['LOAD'].values

        except Exception as e:
            print(f"加载负荷数据失败: {str(e)}")
            raise

    def load_price_data(self, date: str) -> np.ndarray:
        """
        加载电价数据

        Args:
            date: 日期，格式：YYYY-MM-DD

        Returns:
            电价数据数组
        """
        try:
            # 生成96个时间点的电价
            timestamps = pd.date_range(
                start=f"{date} 00:00:00",
                periods=96,
                freq="15min"
            )

            prices = []
            for timestamp in timestamps:
                hour = timestamp.hour
                if hour < 7:  # 谷时段
                    prices.append(0.341)
                elif (8 <= hour < 12) or (14 <= hour < 20):  # 峰时段
                    prices.append(0.977)
                else:  # 平时段
                    prices.append(0.587)

            return np.array(prices)

        except Exception as e:
            print(f"加载电价数据失败: {str(e)}")
            raise

    def _resample_to_15min(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        将数据重采样为15分钟分辨率

        Args:
            data: 输入数据框

        Returns:
            重采样后的数据框
        """
        # 由于原始数据已经是15分钟分辨率，此函数保留但不做处理
        return data

    def save_processed_data(self, data: Dict[str, np.ndarray],
                            date: str, scenario: int = 1):
        """
        保存处理后的数据

        Args:
            data: 处理后的数据字典
            date: 日期
            scenario: 场景编号
        """
        try:
            # 创建保存目录
            save_dir = self.processed_dir / date
            save_dir.mkdir(parents=True, exist_ok=True)

            # 创建时间序列
            timestamps = pd.date_range(
                start=f"{date} 00:00:00",
                periods=96,
                freq="15min"
            )

            # 保存可再生能源数据
            if 'wind' in data and 'solar' in data:
                renewable_df = pd.DataFrame({
                    'timestamp': timestamps,
                    'wind_power': data['wind'],
                    'solar_power': data['solar']
                })
                renewable_df.to_csv(
                    save_dir / f'renewable_scenario_{scenario}.csv',
                    index=False
                )

            # 保存负荷数据（如果存在）
            if 'load' in data:
                load_df = pd.DataFrame({
                    'timestamp': timestamps,
                    'load': data['load']
                })
                load_df.to_csv(
                    save_dir / 'load.csv',
                    index=False
                )

        except Exception as e:
            print(f"保存处理后的数据失败: {str(e)}")
            raise