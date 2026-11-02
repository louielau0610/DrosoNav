"""Optional MDN persistence gate; zero delay preserves the baseline threshold."""
class MDNGate:
    def __init__(self, seconds=0.0):
        if seconds < 0:
            raise ValueError("MDN persistence must be nonnegative")
        self.seconds = seconds
        self.elapsed = 0.0

    def update(self, activity, threshold, dt):
        self.elapsed = self.elapsed + dt if activity > threshold else 0.0
        return activity > threshold and self.elapsed + 1e-12 >= self.seconds
