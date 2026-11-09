"""Resolve versioned analysis components without changing detector behavior."""

import hashlib
import json
import math
from pathlib import Path

from hawk_eye.experiments.outputs import model_parameters

DETECTION_KEYS = {
    'diff_threshold', 'min_area', 'max_area', 'max_raw', 'isolation_radius',
    'region_threshold', 'region_dilate', 'region_area', 'top_k', 'align',
}
MOTION_KEYS = {'motion_prior', 'max_step', 'motion_reset', 'repair_radius'}
SUPPORTED = {
    'court_detection': {'classical-v3', 'disabled'},
    'ball_detection': {'temporal-difference-v1b'},
    'ball_tracking': {'tracklet-v1b', 'quality-tracklet-v2'},
    'motion_filter': {'disabled', 'reachable-v3b'},
}


def add_method_arguments(parser):
    """Expose presets and explicit component configurations."""
    parser.add_argument('--method', choices=['baseline-v1', 'motion-v1'], default='baseline-v1')
    parser.add_argument('--method_config', type=Path, help='JSON component configuration; see configs/methods')


def resolve_method(args):
    """Expand all defaults and assign an immutable configuration fingerprint."""
    from hawk_eye.models.ball_detector.classical import ClassicalBallTracker
    from hawk_eye.models.court_detector.classical import ClassicalCourtDetector

    source = getattr(args, 'method_config', None)
    if source:
        config = json.loads(Path(source).read_text())
    else:
        preset = getattr(args, 'method', 'baseline-v1')
        config = {'name': preset, 'components': {
            key: {'algorithm': algorithm, 'parameters': {}}
            for key, algorithm in {'court_detection': 'classical-v3',
                                   'ball_detection': 'temporal-difference-v1b',
                                   'ball_tracking': 'tracklet-v1b',
                                   'motion_filter': 'disabled'}.items()
        }}
        config['components']['motion_filter']['algorithm'] = (
            'reachable-v3b' if preset == 'motion-v1' else 'disabled')
    if not {'name', 'components'} <= set(config) or set(config) - {'name', 'components', 'runtime'} or not isinstance(config['name'], str):
        raise ValueError('method config requires name and components, with optional runtime')
    runtime = {'court_interval': None, 'court_min_score': 0.5, 'chunk': 900, 'fps_override': None,
               'court_gate_policy': 'strict-v1'}
    configured_runtime = config.get('runtime', {})
    if set(configured_runtime) - set(runtime):
        raise ValueError('unknown runtime setting')
    runtime.update(configured_runtime)
    for key, attribute in (('court_interval', 'court_interval'), ('court_min_score', 'court_min_score'),
                           ('chunk', 'chunk'), ('fps_override', 'fps')):
        value = getattr(args, attribute, None)
        if value is not None:
            runtime[key] = value
    if (type(runtime['chunk']) is not int or runtime['chunk'] < 3 or
            (runtime['court_interval'] is not None and
             (type(runtime['court_interval']) is not int or runtime['court_interval'] < 1))):
        raise ValueError('chunk must be >=3 and court interval positive')
    if not isinstance(runtime['court_min_score'], (int, float)) or not math.isfinite(runtime['court_min_score']):
        raise ValueError('court minimum score must be finite')
    if runtime['fps_override'] is not None and (not isinstance(runtime['fps_override'], (int, float)) or
                                               not math.isfinite(runtime['fps_override']) or runtime['fps_override'] <= 0):
        raise ValueError('fps override must be positive')
    config['runtime'] = runtime
    if runtime['court_gate_policy'] not in ('strict-v1', 'fixed-view-v1'):
        raise ValueError('unknown court gate policy')
    name = config['name']
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in name):
        raise ValueError('method name must use letters, digits, hyphens or underscores')
    components = config['components']
    if set(components) != set(SUPPORTED):
        raise ValueError(f'components must be exactly {sorted(SUPPORTED)}')
    ball_defaults = model_parameters(ClassicalBallTracker)
    tracking_keys = set(ball_defaults) - DETECTION_KEYS - MOTION_KEYS
    groups = {'court_detection': model_parameters(ClassicalCourtDetector),
              'ball_detection': {k: ball_defaults[k] for k in DETECTION_KEYS},
              'ball_tracking': {k: ball_defaults[k] for k in tracking_keys},
              'motion_filter': {k: ball_defaults[k] for k in MOTION_KEYS}}
    tracking_algorithm = components['ball_tracking']['algorithm']
    if tracking_algorithm == 'quality-tracklet-v2':
        groups['ball_tracking'].update(track_scoring='quality', min_track_speed=0.0, chain=True)
    for key, component in components.items():
        if set(component) != {'algorithm', 'parameters'} or component['algorithm'] not in SUPPORTED[key]:
            raise ValueError(f'unsupported {key} component: {component}')
        if set(component['parameters']) - set(groups[key]):
            raise ValueError(f'unknown parameters in {key}')
        groups[key].update(component['parameters'])
    groups['motion_filter']['motion_prior'] = components['motion_filter']['algorithm'] != 'disabled'
    overrides = json.loads(getattr(args, 'params', '{}'))
    if set(overrides) - set(ball_defaults):
        raise ValueError('unknown ball parameter override')
    for key in ('ball_detection', 'ball_tracking', 'motion_filter'):
        groups[key].update({k: v for k, v in overrides.items() if k in groups[key]})
    expected_scoring = 'quality' if tracking_algorithm == 'quality-tracklet-v2' else 'speed-weighted'
    if groups['ball_tracking']['track_scoring'] != expected_scoring:
        raise ValueError('track_scoring must match the selected ball_tracking algorithm')
    components['motion_filter']['algorithm'] = (
        'reachable-v3b' if groups['motion_filter']['motion_prior'] else 'disabled')
    if getattr(args, 'no_court_gate', False):
        components['court_detection']['algorithm'] = 'disabled'
    for key in components:
        components[key]['parameters'] = groups[key]
    ball = {k: v for group in ('ball_detection', 'ball_tracking', 'motion_filter')
            for k, v in groups[group].items()}
    # Validate constructor arguments before creating an output directory.
    ClassicalBallTracker(**ball)
    ClassicalCourtDetector(**groups['court_detection'])
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(config, configuration_sha256=fingerprint, version=f'{name}-{fingerprint[:12]}'), ball
