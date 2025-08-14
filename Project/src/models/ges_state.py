from ..core.absolute_energy_model import AbsoluteEnergyModel
from ...config.system_params import SystemConfig

class GESState:
    def __init__(self, init_mode="baseline"):
        self.model = AbsoluteEnergyModel()
        if init_mode=="top_full":
            self.state = self.model.init_top_full_state()
        else:
            self.state = self.model.init_baseline_state()

    def energy(self): return self.model.absolute_energy(self.state)
    def soc(self): return self.model.soc(self.state)
    def capacity(self): return self.model.capacity
    def baseline_energy(self): return self.model.baseline_energy
    def total_blocks(self): return self.state.sum()

    def charge(self, mwh):
        self.state, g = self.model.charge(self.state, mwh);
        return g
    def discharge(self, mwh):
        self.state, d = self.model.discharge(self.state, mwh);
        return d

    def summary(self):
        p = SystemConfig.phys
        return {
            'absolute_energy_mwh': self.energy(),
            'capacity_mwh': self.capacity(),
            'baseline_energy_mwh': self.baseline_energy(),
            'soc_percent': self.soc()*100,
            'soc_min_line': p.soc_min * self.capacity(),
            'soc_max_line': p.soc_max * self.capacity(),
            'total_blocks': self.total_blocks()
        }

if __name__ == "__main__":
    gs = GESState()
    print("初始:", gs.summary())
    print("充电 20:", gs.charge(20)); print(gs.summary())
    print("再充 90:", gs.charge(90)); print(gs.summary())
    print("放电 30:", gs.discharge(30)); print(gs.summary())