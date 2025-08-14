import numpy as np
from typing import Optional
from config.system_params import SystemConfig


class EnergyCalculator:
    """重力储能系统能量计算器 - 修正版本"""

    def __init__(self):
        """初始化能量计算器"""
        self.config = SystemConfig
        self.params = self.config.GES_PARAMS

    def calculate_available_energy(self, state_matrix: np.ndarray) -> float:
        """
        计算当前可用能量 - 基于正确的物理模型

        Args:
            state_matrix: 系统状态矩阵 (num_layers × num_columns)

        Returns:
            可用能量(MWh)
        """
        total_energy = 0.0

        for layer in range(self.params['num_layers']):
            blocks_in_layer = np.sum(state_matrix[layer, :])
            if blocks_in_layer > 0:
                # 物理层号 = 总层数 - 矩阵层号
                # 矩阵layer=0对应物理顶层，矩阵layer=34对应物理底层
                physical_layer = self.params['num_layers'] - layer
                height = physical_layer * self.params['layer_height']

                # 能量计算：E = m * g * h * η / 3.6e9 (转换为MWh)
                layer_energy = (blocks_in_layer * height * self.params['gravity'] *
                                self.params['mass_block'] * self.params['efficiency'] / 3.6e9)
                total_energy += layer_energy

        return total_energy

    def calculate_charging_capacity(self,
                                    state_matrix: np.ndarray,
                                    power_limit: Optional[float] = None) -> float:
        """
        计算可用充电容量

        Args:
            state_matrix: 系统状态矩阵
            power_limit: 功率限制 (MW)

        Returns:
            可用充电容量(MWh)
        """
        # 计算还能存储多少能量
        max_capacity = self.config.get_max_capacity()
        current_energy = self.calculate_available_energy(state_matrix)
        available_capacity = max_capacity - current_energy

        # 考虑充电效率
        if power_limit is not None:
            # 功率限制下的充电容量
            time_constrained_capacity = abs(power_limit) * self.params['efficiency']
            available_capacity = min(available_capacity, time_constrained_capacity)

        return max(0, available_capacity)

    def calculate_discharging_capacity(self,
                                       state_matrix: np.ndarray,
                                       power_limit: Optional[float] = None) -> float:
        """
        计算可用放电容量

        Args:
            state_matrix: 系统状态矩阵
            power_limit: 功率限制 (MW)

        Returns:
            可用放电容量(MWh)
        """
        available_energy = self.calculate_available_energy(state_matrix)

        if power_limit is not None:
            # 功率限制下的放电容量
            time_constrained_capacity = power_limit / self.params['efficiency']
            available_energy = min(available_energy, time_constrained_capacity)

        return max(0, available_energy)

    def can_charge(self, state_matrix: np.ndarray, energy_amount: float) -> bool:
        """
        检查是否可以充电指定能量

        Args:
            state_matrix: 系统状态矩阵
            energy_amount: 充电能量(MWh)

        Returns:
            是否可以充电
        """
        available_capacity = self.calculate_charging_capacity(state_matrix)
        return energy_amount <= available_capacity

    def can_discharge(self, state_matrix: np.ndarray, energy_amount: float) -> bool:
        """
        检查是否可以放电指定能量

        Args:
            state_matrix: 系统状态矩阵
            energy_amount: 放电能量(MWh)

        Returns:
            是否可以放电
        """
        available_energy = self.calculate_discharging_capacity(state_matrix)
        return energy_amount <= available_energy

    def update_state_matrix_charge(self,
                                   state_matrix: np.ndarray,
                                   energy_amount: float) -> np.ndarray:
        """
        更新状态矩阵（充电操作）

        充电规则：从物理底层开始添加重力块
        在矩阵中对应从下往上填充（从大索引到小索引）

        Args:
            state_matrix: 当前状态矩阵
            energy_amount: 充电能量(MWh)

        Returns:
            更新后的状态矩阵
        """
        P_matrix = state_matrix.copy()
        remaining_energy = energy_amount
        P_max = self.params['P_max']

        # 从物理底层开始充电（矩阵的底部，即大索引）
        for layer in range(self.params['num_layers'] - 1, -1, -1):
            if remaining_energy <= 0:
                break

            for col in range(self.params['num_columns']):
                if P_matrix[layer, col] < P_max and remaining_energy > 0:
                    # 计算添加一个块需要的能量
                    physical_layer = self.params['num_layers'] - layer
                    height = physical_layer * self.params['layer_height']
                    energy_per_block = (height * self.params['gravity'] *
                                        self.params['mass_block'] /
                                        (3.6e9 / self.params['efficiency']))  # 充电需要更多能量

                    if energy_per_block <= remaining_energy:
                        P_matrix[layer, col] += 1
                        remaining_energy -= energy_per_block
                    else:
                        break

            # 如果这一层填满了，继续到下一层
            if np.all(P_matrix[layer, :] >= P_max):
                continue

        return P_matrix

    def update_state_matrix_discharge(self,
                                      state_matrix: np.ndarray,
                                      energy_amount: float) -> np.ndarray:
        """
        更新状态矩阵（放电操作）

        放电规则：从物理顶层开始移除重力块
        在矩阵中对应从上往下清空（从小索引到大索引）

        Args:
            state_matrix: 当前状态矩阵
            energy_amount: 放电能量(MWh)

        Returns:
            更新后的状态矩阵
        """
        P_matrix = state_matrix.copy()
        remaining_energy = energy_amount

        # 从物理顶层开始放电（矩阵的顶部，即小索引）
        for layer in range(self.params['num_layers']):
            if remaining_energy <= 0:
                break

            for col in range(self.params['num_columns']):
                if P_matrix[layer, col] > 0 and remaining_energy > 0:
                    # 计算移除一个块能获得的能量
                    physical_layer = self.params['num_layers'] - layer
                    height = physical_layer * self.params['layer_height']
                    energy_per_block = (height * self.params['gravity'] *
                                        self.params['mass_block'] *
                                        self.params['efficiency'] / 3.6e9)

                    if energy_per_block <= remaining_energy:
                        P_matrix[layer, col] -= 1
                        remaining_energy -= energy_per_block
                    else:
                        break

            # 如果这一层清空了，继续到下一层
            if np.all(P_matrix[layer, :] == 0):
                continue

        return P_matrix

    def calculate_soc(self, state_matrix: np.ndarray) -> float:
        """
        计算当前SOC（荷电状态）

        Args:
            state_matrix: 系统状态矩阵

        Returns:
            SOC值 (0-1)
        """
        current_energy = self.calculate_available_energy(state_matrix)
        max_capacity = self.config.get_max_capacity()
        return current_energy / max_capacity if max_capacity > 0 else 0

    def get_layer_info(self, state_matrix: np.ndarray) -> dict:
        """
        获取各层详细信息

        Args:
            state_matrix: 系统状态矩阵

        Returns:
            各层信息字典
        """
        layer_info = {}

        for layer in range(self.params['num_layers']):
            blocks_count = np.sum(state_matrix[layer, :])
            physical_layer = self.params['num_layers'] - layer
            height = physical_layer * self.params['layer_height']

            if blocks_count > 0:
                layer_energy = (blocks_count * height * self.params['gravity'] *
                                self.params['mass_block'] * self.params['efficiency'] / 3.6e9)
            else:
                layer_energy = 0

            layer_info[f'layer_{layer}'] = {
                'matrix_layer': layer,
                'physical_layer': physical_layer,
                'blocks_count': blocks_count,
                'height': height,
                'energy': layer_energy
            }

        return layer_info

    def validate_state_matrix(self, state_matrix: np.ndarray) -> bool:
        """
        验证状态矩阵的有效性

        Args:
            state_matrix: 系统状态矩阵

        Returns:
            是否有效
        """
        # 检查矩阵尺寸
        if state_matrix.shape != (self.params['num_layers'], self.params['num_columns']):
            return False

        # 检查每个位置的块数是否在有效范围内
        if np.any(state_matrix < 0) or np.any(state_matrix > self.params['P_max']):
            return False

        # 检查重力约束：上层不能有块而下层没有块
        for col in range(self.params['num_columns']):
            blocks_found = False
            for layer in range(self.params['num_layers']):
                if state_matrix[layer, col] > 0:
                    if not blocks_found:
                        blocks_found = True
                elif blocks_found:
                    # 发现了空隙：上面有块，下面没有块
                    return False

        return True