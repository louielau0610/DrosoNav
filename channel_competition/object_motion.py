"""Track association and smooth interpolation for the recurrent policy."""

def smooth_fraction(value, lower, upper):
    fraction = ((value - lower) / (upper - lower)).clamp(0.0, 1.0)
    return fraction.square() * (3.0 - 2.0 * fraction)


def same_tracks(keys, old_keys):
    return (keys[:, :, None] == old_keys[:, None, :]) & (keys > 0)[:, :, None]
