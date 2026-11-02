"""Differential-wheel response perturbation, for explicit simulator experiments."""
def wheel_response(v,w,left_gain=1.,right_gain=1.,separation=.3135):
    left=(v-w*separation/2)*left_gain
    right=(v+w*separation/2)*right_gain
    return (left+right)/2,(right-left)/separation
