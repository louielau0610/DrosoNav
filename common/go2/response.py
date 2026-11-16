"""The active training/prediction plant is calibrated for legged Go2 only."""
import json
from pathlib import Path

DEFAULT_CALIBRATION=Path(__file__).resolve().parents[2]/'channel_competition/models/response.json'


def load_response(path=None):
    path=Path(path) if path is not None else DEFAULT_CALIBRATION
    result=json.loads(path.read_text(encoding='utf-8'))
    if result.get('platform')!='Go2':
        raise ValueError('A legged Go2 response calibration is required; the wheel-body calibration is archived.')
    return result
