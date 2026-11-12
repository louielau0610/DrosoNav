"""Cross-cue contrasts and familiarity-guided remapping on the repaired front end.

Basnak et al. (2025), doi:10.1038/s41593-024-01823-z, support familiarity-
dependent cue influence and remapping. The innovation contrasts, Gaussian
covariance, bounded context banks and experience prior here are ENGINEERING
abstractions, not the paper's synaptic equation or MaleCNS measured wiring.
The ordinary variant removes the experience prior, retaining every other step.
"""
from dataclasses import dataclass
import numpy as np

from common.go2w.navigation import wrap
from transient_persistent.registered_mapping import RegisteredHeading, RegisteredParameters


@dataclass
class CrossCueParameters(RegisteredParameters):
    anchor_rule: str = 'innovation'
    familiarity_seconds: float = 2.


class CrossCueHeading(RegisteredHeading):
    def __init__(self, backend='ordinary', parameters=None, initial_heading=0.):
        super().__init__(backend, parameters or CrossCueParameters(), initial_heading)
        self.deferred = []
        self.conflicts = self.familiar_decisions = self.abstentions = 0

    def _contrast(self, first, anchor):
        h = first['h']-anchor['h']
        # Shared heading and gyro-transport terms cancel. Cross-covariance is
        # retained; we do not count the two heading uncertainties twice.
        variance = float(h@self.covariance@h+first['noise']+anchor['noise'])
        error = float(wrap(first['error']-anchor['error']))
        return error, variance

    def _choose(self, phases, position, age, elapsed, new):
        self.deferred = []
        candidates = {}
        for identity, phase in phases.items():
            if identity in new: continue
            items = [self._measurement(e, phase, position, age) for e in self.memories[identity]]
            items = [m for m in items if m is not None]
            if items: candidates[identity] = items
        if len(candidates) < 2:
            return super()._choose(phases, position, age, elapsed, new)
        score = lambda m: m['error']**2/m['variance']+np.log(m['variance'])
        best = {identity: min(items, key=score) for identity, items in candidates.items()}
        names = list(best)
        error, variance = self._contrast(best[names[0]], best[names[1]])
        if abs(error) <= max(self.p.expression_gate, 3*np.sqrt(variance)):
            return super()._choose(phases, position, age, elapsed, new)
        self.conflicts += 1
        ordinary_anchor = min(best, key=lambda identity: score(best[identity]))
        if self.p.anchor_rule == 'familiar':
            def familiar_score(identity):
                item = best[identity]
                exposure = item['entry'].get('exposure_s', 0.)
                return score(item)-2*np.log1p(exposure/self.p.familiarity_seconds)
            anchor_name = min(best, key=familiar_score)
            self.familiar_decisions += int(anchor_name != ordinary_anchor)
        else:
            anchor_name = ordinary_anchor
        anchor = self._select(anchor_name, phases[anchor_name], position, age, elapsed)
        if anchor is None:
            self.abstentions += 1
            return []
        chosen = [(anchor['entry'], phases[anchor_name])]
        for identity, items in candidates.items():
            if identity == anchor_name: continue
            def contrast_score(item):
                e, v = self._contrast(item, anchor)
                return e*e/v+np.log(v)
            selected = min(items, key=contrast_score)
            error, variance = self._contrast(selected, anchor)
            if abs(error) <= max(self.p.expression_gate, 3*np.sqrt(variance)):
                self._accept(identity, selected)
                chosen.append((selected['entry'], phases[identity]))
            else:
                self.deferred.append((identity, phases[identity]))
        return chosen

    def _after_observations(self, accepted, position, age, elapsed):
        for item in accepted:
            entry = item['entry']
            entry['exposure_s'] = entry.get('exposure_s', 0.)+elapsed
        # Only after supported observations have corrected the shared heading
        # may a conflicting cue initialize a replacement context. Its own
        # rejected measurement has not moved the heading used for that target.
        for identity, phase in self.deferred:
            self._quarantine(identity, phase, position, age, elapsed)

    def update(self, *args, **kwargs):
        result = super().update(*args, **kwargs)
        self.last.update(contrast_conflicts=self.conflicts, familiar_decisions=self.familiar_decisions,
                         contrast_abstentions=self.abstentions)
        result.update(self.last)
        return result

    def budget(self):
        result = super().budget()
        result['exposure_state_scalars'] = sum(len(bank) for bank in self.memories.values())
        result['anchor_rule'] = self.p.anchor_rule
        return result
