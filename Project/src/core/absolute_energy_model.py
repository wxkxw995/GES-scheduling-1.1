import numpy as np
from ...config.system_params import SystemConfig

class AbsoluteEnergyModel:
    def __init__(self):
        self.cfg = SystemConfig
        self.p = self.cfg.phys
        self.cap_per_layer = self.p.blocks_per_cell_max * self.p.num_columns
        self.capacity = self.cfg.get_max_capacity()
        self.baseline_energy = self.cfg.GES_PARAMS['baseline_energy_mwh']

    def init_baseline_state(self):
        S = np.zeros((self.p.num_layers, self.p.num_columns), dtype=float)
        for layer in self.cfg.bottom_layers():
            S[layer, :] = self.p.blocks_per_cell_max
        return S

    def init_top_full_state(self):
        S = np.zeros((self.p.num_layers, self.p.num_columns), dtype=float)
        for layer in self.cfg.top_layers():
            S[layer, :] = self.p.blocks_per_cell_max
        return S

    def absolute_energy(self, S: np.ndarray) -> float:
        m,g,eff = self.p.mass_block, self.p.gravity, self.p.efficiency
        denom = 3.6e9
        total = 0.0
        for layer in range(self.p.num_layers):
            cnt = S[layer, :].sum()
            if cnt <= 0: continue
            h = self.cfg.physical_height(layer)
            total += cnt * m * g * h * eff / denom
        return total

    def soc(self, S: np.ndarray) -> float:
        return self.absolute_energy(S)/self.capacity if self.capacity>0 else 0.0

    def total_blocks_expected(self):
        return self.cap_per_layer * self.p.bottom_layers_count

    def validate_conservation(self, S):
        total = S.sum()
        exp = self.total_blocks_expected()
        if abs(total-exp)>1e-6:
            raise ValueError(f"块数不守恒 {total} != {exp}")
        if (S< -1e-9).any(): raise ValueError("负块数出现")
        if (S> self.p.blocks_per_cell_max+1e-9).any():
            raise ValueError("单元格超过上限")
        return True

    def charge(self, S, req_mwh: float):
        if req_mwh<=0: return S,0.0
        current_E = self.absolute_energy(S)
        max_E = self.capacity * self.p.soc_max
        can_gain = max_E - current_E
        if can_gain<=1e-9: return S,0.0
        target = min(req_mwh, can_gain)

        bottom_layers = list(reversed(self.cfg.bottom_layers()))
        top_layers = self.cfg.top_layers()
        m,g,eff = self.p.mass_block, self.p.gravity, self.p.efficiency
        denom = 3.6e9
        heights = [self.cfg.physical_height(i) for i in range(self.p.num_layers)]
        gained=0.0

        for tgt in top_layers:
            if gained>=target-1e-9: break
            for col in range(self.p.num_columns):
                if gained>=target-1e-9: break
                free = self.p.blocks_per_cell_max - S[tgt,col]
                if free<=0: continue
                for src in bottom_layers:
                    if gained>=target-1e-9 or free<=0: break
                    if S[src,col]<=0: continue
                    move = 1.0
                    dE = m*g*(heights[tgt]-heights[src])*eff/denom
                    if dE<=0: continue
                    if gained + dE > target: break  # 粒度 1 块
                    S[src,col]-=move
                    S[tgt,col]+=move
                    free-=move
                    gained+=dE
        self.validate_conservation(S)
        return S,gained

    def discharge(self, S, req_mwh: float):
        if req_mwh<=0: return S,0.0
        current_E = self.absolute_energy(S)
        min_E = self.capacity * self.p.soc_min
        can_drop = current_E - min_E
        if can_drop<=1e-9: return S,0.0
        target = min(req_mwh, can_drop)

        top_layers = self.cfg.top_layers()
        bottom_layers = list(reversed(self.cfg.bottom_layers()))
        m,g,eff = self.p.mass_block, self.p.gravity, self.p.efficiency
        denom = 3.6e9
        heights = [self.cfg.physical_height(i) for i in range(self.p.num_layers)]
        released=0.0

        for src in top_layers:
            if released>=target-1e-9: break
            for col in range(self.p.num_columns):
                while S[src,col]>0 and released<target-1e-9:
                    placed=False
                    for tgt in bottom_layers:
                        if S[tgt,col] < self.p.blocks_per_cell_max:
                            dE = m*g*(heights[src]-heights[tgt])*eff/denom
                            if released + dE > target: placed=True; break
                            S[src,col]-=1
                            S[tgt,col]+=1
                            released+=dE
                            placed=True
                            break
                    if not placed: break
        self.validate_conservation(S)
        return S,released