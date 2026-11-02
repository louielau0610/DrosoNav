"""Readout interventions; full mode preserves the original controller exactly.

no_dnp01/no_mdn disable their control readouts, not neurons or recurrent edges.
direct replaces LC4 readout at the same azimuth samples, disables both downstream
readouts; the caller also bypasses the DNa02 tie break. Networks still run for telemetry.
"""
import numpy as np

MODES = ("full", "direct", "no_dnp01", "no_mdn")


def select_readout(mode, neural_dev, azimuths, input_azimuths, drive_map, dnp01, mdn,
                   missing_sectors=None):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "direct":
        if missing_sectors:
            from fusion.degradation import interpolate_observed
            observed = interpolate_observed(azimuths, input_azimuths, drive_map, missing_sectors)
            return np.maximum(np.nan_to_num(observed, nan=0.0), 0.0), 0.0, 0.0
        return (np.maximum(np.interp(azimuths, input_azimuths, drive_map,
                                     left=0.0, right=0.0), 0.0), 0.0, 0.0)
    return neural_dev, (0.0 if mode == "no_dnp01" else dnp01), (0.0 if mode == "no_mdn" else mdn)
