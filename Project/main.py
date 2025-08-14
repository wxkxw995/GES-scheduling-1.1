# -*- coding: utf-8 -*-
"""
Bilevel Optimization Main Program
Current Time: 2025-08-07 08:50:45
User: wxk
"""

import os
import sys
import logging
import numpy as np
from pathlib import Path
from datetime import datetime
import geatpy as ea

from config.system_params import SystemConfig
from src.data_processor import DataLoader, DataPreprocessor
from src.optimizer import BiLevelOptimizer


def setup_logging(log_dir: Path) -> logging.Logger:
    """
    设置日志记录

    Args:
        log_dir: 日志保存目录

    Returns:
        日志记录器
    """
    # 创建日志目录
    log_dir.mkdir(parents=True, exist_ok=True)

    # 创建日志记录器
    logger = logging.getLogger('BilevelOptimization')
    logger.setLevel(logging.INFO)

    # 创建文件处理器
    log_file = log_dir / f'optimization_{datetime.now():%Y%m%d_%H%M%S}.log'
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 设置日志格式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器（先加处理器再开始 log，避免丢第一条日志）
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger


def main():
    """主程序入口"""
    # 获取项目根目录
    root_dir = Path(__file__).parent

    # 设置日志记录
    log_dir = root_dir / 'logs'
    logger = setup_logging(log_dir)
    logger.info(f"geatpy version: {getattr(ea, '__version__', 'unknown')}")

    try:
        logger.info("开始执行重力储能系统双层优化程序...")
        logger.info(f"当前时间: {datetime.now():%Y-%m-%d %H:%M:%S}")
        logger.info(f"当前用户: {os.getenv('USER', 'kanghong625-prog')}")

        # 1. 加载数据（96 点/天）
        logger.info("加载数据...")
        data_loader = DataLoader(root_dir / 'data')

        # 设定目标日期
        target_date = "2019-01-01"  # 使用统一的日期

        # 加载可再生能源数据（96 点）
        renewable_data = data_loader.load_renewable_data(date=target_date)  # dict: {'wind':96, 'solar':96}

        # 加载负荷数据（96 点）
        load_data = data_loader.load_load_data(date=target_date)            # (96,)

        # 加载电价数据（96 点）
        price_data = data_loader.load_price_data(date=target_date)          # (96,)

        # 2. 数据预处理：从 96 点抽取每小时“整点”（24 点）
        logger.info("预处理数据（抽取每小时整点）...")
        preprocessor = DataPreprocessor()

        # 说明：这里不对价格做标准化，保持原始单位用于经济收益计算
        ren_w_24 = preprocessor.sample_hourly_on_the_hour(renewable_data['wind'])
        ren_s_24 = preprocessor.sample_hourly_on_the_hour(renewable_data['solar'])
        load_24  = preprocessor.sample_hourly_on_the_hour(load_data)
        price_24 = preprocessor.sample_hourly_on_the_hour(price_data)

        # 便捷包一层 dict 给优化器
        renewable_upper = {'wind': ren_w_24, 'solar': ren_s_24}

        # 自检日志
        logger.info(f"上层数据长度检查：wind={len(ren_w_24)}, solar={len(ren_s_24)}, load={len(load_24)}, price={len(price_24)}")
        logger.info(f"样例（前3个整点）：price={price_24[:3]}, load={load_24[:3]}, wind={ren_w_24[:3]}, solar={ren_s_24[:3]}")

        # 3. 创建结果目录
        results_dir = root_dir / 'results' / f'optimization_{datetime.now():%Y%m%d_%H%M%S}'
        results_dir.mkdir(parents=True, exist_ok=True)

        # 4. 初始化优化器（注意 config 传字典）
        logger.info("初始化优化器...")
        optimizer = BiLevelOptimizer(
            config=SystemConfig.OPTIMIZATION_PARAMS,
            save_dir=results_dir,
            logger=logger
        )

        # 5. 执行优化（传入 24 点的上层数据）
        logger.info("开始优化过程...")
        results = optimizer.optimize(
            renewable_data=renewable_upper,  # {'wind':24, 'solar':24}
            load_data=load_24,               # (24,)
            price_data=price_24              # (24,)
        )

        # 6. 保存结果（按你当前 optimizer 的返回结构）
        logger.info("保存优化结果...")
        np.save(results_dir / 'upper_level_solution.npy',
                results['upper_level']['best_solution'])
        np.save(results_dir / 'lower_level_solution.npy',
                results['lower_level']['best_solution'])

        # 记录关键指标
        with open(results_dir / 'optimization_summary.txt', 'w', encoding='utf-8') as f:
            f.write("优化结果汇总\n")
            f.write("=" * 50 + "\n")
            f.write(f"优化时间: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            f.write(f"上层帕累托解数量: {results['upper_level']['pareto_size']}\n")
            f.write(f"下层帕累托解数量: {results['lower_level']['pareto_size']}\n")

            # 上层目标值
            f.write("\n上层优化目标值:\n")
            for i, obj in enumerate(['经济效益', '碳排放', '系统损耗']):
                f.write(f"{obj}: {results['upper_level']['final_objectives'][0, i]:.2f}\n")

            # 下层目标值
            f.write("\n下层优化目标值:\n")
            for i, obj in enumerate(['经济效益', '弃风弃光', '启停次数']):
                f.write(f"{obj}: {results['lower_level']['final_objectives'][0, i]:.2f}\n")

        logger.info("优化程序执行完成!")

    except Exception as e:
        logger.error(f"程序执行出错: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
