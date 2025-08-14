"""
绝对势能容量版 system_params.py
容量 = 顶部八层满的绝对势能 (≈102.14 MWh)
baseline (initial) = 底部八层满 (≈14.59 MWh)
SOC = absolute_energy / capacity
"""
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class AbsoluteEnergyParams:
    num_layers: int = 35
    num_columns: int = 33
    blocks_per_cell_max: int = 48
    layer_height: float = 4.0
    mass_block: float = 25000.0
    gravity: float = 9.8
    efficiency: float = 0.94
    bottom_layers_count: int = 8
    top_layers_count: int = 8
    soc_min: float = 0.10
    soc_max: float = 0.90

class SystemConfig:
    phys = AbsoluteEnergyParams()

    GES_PARAMS: Dict[str, Any] = {}
    TIME_PARAMS: Dict[str, Any] = {}
    OPTIMIZATION_PARAMS: Dict[str, Any] = {}
    ECONOMIC_PARAMS: Dict[str, Any] = {}
    CONSTRAINT_PARAMS: Dict[str, Any] = {}

    @classmethod
    def top_layers(cls):
        return list(range(0, cls.phys.top_layers_count))

    @classmethod
    def bottom_layers(cls):
        start = cls.phys.num_layers - cls.phys.bottom_layers_count
        return list(range(start, cls.phys.num_layers))

    @classmethod
    def physical_height(cls, layer_index: int) -> float:
        pl = cls.phys.num_layers - layer_index
        return pl * cls.phys.layer_height

    @classmethod
    def _layer_block_capacity(cls):
        return cls.phys.blocks_per_cell_max * cls.phys.num_columns

    @classmethod
    def compute_top_full_energy(cls) -> float:
        cap_layer = cls._layer_block_capacity()
        k = cls.phys.mass_block * cls.phys.gravity * cls.phys.efficiency / 3.6e9
        total = 0.0
        for layer in cls.top_layers():
            total += cap_layer * cls.physical_height(layer) * k
        return total

    @classmethod
    def compute_bottom_full_energy(cls) -> float:
        cap_layer = cls._layer_block_capacity()
        k = cls.phys.mass_block * cls.phys.gravity * cls.phys.efficiency / 3.6e9
        total = 0.0
        for layer in cls.bottom_layers():
            total += cap_layer * cls.physical_height(layer) * k
        return total

    @classmethod
    def init_compat_dicts(cls):
        top_full = cls.compute_top_full_energy()
        bottom_full = cls.compute_bottom_full_energy()
        cls.GES_PARAMS = {
            'num_layers': cls.phys.num_layers,
            'num_columns': cls.phys.num_columns,
            'layer_height': cls.phys.layer_height,
            'mass_block': cls.phys.mass_block,
            'efficiency': cls.phys.efficiency,
            'gravity': cls.phys.gravity,
            'blocks_per_cell_max': cls.phys.blocks_per_cell_max,
            'top_layers_count': cls.phys.top_layers_count,
            'bottom_layers_count': cls.phys.bottom_layers_count,
            'max_capacity_mwh': top_full,
            'baseline_energy_mwh': bottom_full,
            'initial_energy_mwh': bottom_full,
            'soc_min_ratio': cls.phys.soc_min,
            'soc_max_ratio': cls.phys.soc_max,
        }
        cls.TIME_PARAMS = {
            'upper_intervals': 24,
            'lower_intervals': 96,
            'interval_ratio': 4
        }
        cls.OPTIMIZATION_PARAMS = {
            'population_size': 500,
            'total_generations': 400,
            'crossover_prob': 0.8,
            'mutation_prob': {
                'phase1': 0.6,
                'phase2': 0.5,
                'phase3': 0.2
            },
            'phase_generations': {
                'phase1': 150,
                'phase2': 150,
                'phase3': 100
            }
        }
        cls.ECONOMIC_PARAMS = {
            'price_periods': {
                'valley': {'hours': [0,1,2,3,4,5,6], 'price': 0.341},
                'peak':   {'hours': [8,9,10,11,14,15,16,17,18,19], 'price': 0.977},
                'normal': {'hours': [7,12,13,20,21,22,23], 'price': 0.587}
            },
            'season_factors': {
                'summer': 1.15,
                'winter': 1.10,
                'spring': 1.0,
                'autumn': 1.0
            }
        }
        cls.CONSTRAINT_PARAMS = {
            'power_limits': {
                'max_charge': -25.92,
                'max_discharge': 25.92
            },
            'energy_limits': {
                'min_soc': cls.phys.soc_min,
                'max_soc': cls.phys.soc_max
            },
            'ramp_rate': 0.2
        }

    @classmethod
    def get_max_capacity(cls):
        return cls.GES_PARAMS['max_capacity_mwh']

    @classmethod
    def get_initial_energy(cls):
        return cls.GES_PARAMS['initial_energy_mwh']

SystemConfig.init_compat_dicts()

if __name__ == "__main__":
    from pprint import pprint
    pprint(SystemConfig.GES_PARAMS)