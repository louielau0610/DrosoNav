"""Optional multi-cycle cancellation memory; requests the unchanged recovery."""
import math
from collections import deque
from progress_recovery import ProgressRecovery


class RecoveryWindowMemory(ProgressRecovery):
    HISTORY = 24.0

    def reset(self):
        super().reset()
        self.history = deque()
        self.history_stats = {}
        self.trigger_source = None

    def update(self, distance, speed, dt, detour_active=False, position=None, required_windows=None):
        valid = (position is not None and len(position) == 2 and dt > 0 and
                 all(math.isfinite(float(x)) for x in (*position, distance, speed, dt)))
        blocked = detour_active or self.time + dt < self.cooldown_until
        strict = super().update(distance, speed, dt, detour_active, position, required_windows)
        if blocked or not valid:
            self.history.clear()
            self.history_stats = {}
            self.trigger_source = None
            return strict
        self.history.append((self.time, float(distance), float(speed), float(dt), tuple(position)))
        while self.history and self.time-self.history[0][0]+self.history[0][3] > self.HISTORY+1e-8:
            self.history.popleft()
        if strict:
            self.trigger_source = 'strict_8s'
            self.history.clear()
            return True
        if self.elapsed > 1e-9 or sum(x[3] for x in self.history) < self.HISTORY-1e-8:
            return False
        a=list(self.history)
        elapsed=sum(x[3] for x in a);path=sum(abs(x[2])*x[3] for x in a)
        moving=forward=reverse=0.;sign=switches=0
        for _,_,v,d,_ in a:
            z=1 if v>.03 else -1 if v<-.03 else 0
            if z:
                moving+=d;switches+=int(sign!=0 and sign!=z);sign=z
                if z>0:forward+=abs(v)*d
                else:reverse+=abs(v)*d
        gain=a[0][1]-a[-1][1]
        efficiency=math.dist(a[0][4],a[-1][4])/path if path else 0.
        cancellation=(path>=self.MIN_PATH and moving>=self.MOVING_FRACTION*elapsed and
                      gain<self.MIN_GAIN and efficiency<=self.MAX_DISPLACEMENT_EFFICIENCY and
                      switches>=self.MIN_SWITCHES and min(forward,reverse)>=self.MIN_DIRECTION_PATH)
        self.history_stats=dict(history_s=elapsed,history_gain=gain,history_path=path,
                               history_efficiency=efficiency,history_switches=switches,
                               history_cancellation=cancellation)
        if not cancellation:
            return False
        self.bad=0
        self.cooldown_until=self.time+self.COOLDOWN
        self.last_class='triggered_long_cancellation'
        self.trigger_source='rolling_24s'
        self.history.clear()
        return True

    def status(self):
        return dict(super().status(), progress_trigger_source=self.trigger_source,
                    progress_history=self.history_stats)
