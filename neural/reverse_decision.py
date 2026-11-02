"""Engineering debounce of the MDN decision; activity and threshold are untouched."""
class ReverseDecision:
    def __init__(self, frames=3):
        if frames < 1:
            raise ValueError('frames must be positive')
        self.frames = frames
        self.active = False
        self.on = self.off = 0

    def update(self, requested):
        self.on = self.on + 1 if requested else 0
        self.off = self.off + 1 if not requested else 0
        if not self.active and self.on >= self.frames:
            self.active = True
        if self.active and self.off >= self.frames:
            self.active = False
        return self.active
