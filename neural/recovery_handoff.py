"""Bounded recovery handoff: retain progress-based release; extend hard cap only."""
from recovery_feasibility import FeasibleRecovery


class RecoveryHandoff(FeasibleRecovery):
    # The old six-second cap included braking/alignment and forced an unsafe
    # behavioral handoff before sustained goal progress had been established.
    # All clearance, motion, braking and progress release thresholds stay fixed.
    DURATION = 12.0
