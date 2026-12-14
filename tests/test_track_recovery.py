"""Exercise conservative, image-space recovery from offline tracks."""

from copy import deepcopy
import unittest

import numpy as np

from hawk_eye.pipelines.track_recovery import recover


def scene(missing, dx=0, scale=1):
    tracks, candidates, camera = [], [], []
    for i in range(30):
        common = dict(frame=i, state='STABILIZABLE' if dx else 'STATIC', shot=0)
        camera.append(dict(**common, dx=dx, dy=0, rotation=0, scale=1,
                           cut=False, reliable=i > 0))
        x, y = (150 + (8 + dx) * i) * scale, 150 * scale
        point = dict(x=x, y=y, score=0.8)
        candidates.append(dict(**common, candidates=[point]))
        row = dict(**common, source='observed', rank=1, score=1.0, track_id=1,
                   position=[x, y])
        if i in missing:
            row.update(source='missing', rank=None, score=0.0, track_id=None,
                       position=None)
        tracks.append(row)
    return tracks, candidates, camera, (round(720 * scale), round(1280 * scale)), 30


class TrackRecoveryTest(unittest.TestCase):
    def test_keeps_existing_decisions_and_ranks_only_supported_candidates(self):
        data = scene([12, 13])
        data[1][12]['candidates'].insert(0, dict(x=400, y=200, score=1))
        data[1][13]['candidates'].clear()
        before = deepcopy(data)
        out = recover(*data)
        self.assertEqual(data, before)
        self.assertEqual(out[:12] + out[14:], data[0][:12] + data[0][14:])
        self.assertEqual((out[12]['source'], out[12]['rank']), ('recovered', 2))
        self.assertEqual(out[13]['source'], 'interpolated')
        self.assertIsNone(out[13]['rank'])
        self.assertEqual(out[13]['position'], [254, 150])

    def test_recovery_requires_reliable_same_shot_observations(self):
        for kind in ('cut', 'reliable', 'shot', 'track_id', 'pre_release',
                     'non_play', 'interpolated'):
            with self.subTest(kind=kind):
                data = scene([10])
                tracks, _, camera, *_ = data
                if kind in ('cut', 'reliable'):
                    camera[11][kind] = kind == 'cut'
                elif kind in ('shot', 'track_id'):
                    tracks[11][kind] = 3
                elif kind == 'interpolated':
                    tracks[11].update(source=kind, rank=None, score=0.75)
                else:
                    tracks[10]['source'] = kind
                    if kind == 'non_play':
                        tracks[10]['state'] = 'NON_PLAY'
                self.assertEqual(recover(*data), tracks)

    def test_no_unsupported_endpoints_in_either_direction(self):
        data = scene([0, 1, 2, 27, 28, 29])
        for t in (0, 29):
            data[1][t]['candidates'].clear()
        result = recover(*data)
        for t in (1, 2, 27, 28):
            self.assertEqual(result[t]['source'], 'recovered')
        for t in (0, 29):
            self.assertIsNone(result[t]['position'])

    def test_edge_hole_needs_a_later_observation(self):
        data = scene(range(24, 30))
        for t in (25, 26, 27, 28, 29):
            data[1][t]['candidates'].clear()
        data[1][29]['candidates'].append(dict(x=382, y=150, score=1))
        self.assertIsNone(recover(*data)[29]['position'])
        data[1][28]['candidates'].append(dict(x=374, y=150, score=1))
        out = recover(*data)
        self.assertEqual(out[25]['source'], 'interpolated')
        self.assertEqual(out[29]['source'], 'recovered')

    def test_turn_at_end_requires_two_confirmations(self):
        data = scene(range(26, 30))
        for i in (27, 28, 29):
            data[1][i]['candidates'][0].update(x=358, y=150 + 8 * (i - 26))
        self.assertEqual(recover(*data)[27]['position'], [358, 158])
        data[1][29]['candidates'].clear()
        self.assertIsNone(recover(*data)[27]['position'])

    def test_interpolation_requires_motion_and_strong_anchors(self):
        data = scene([12])
        data[1][12]['candidates'].clear()
        data[1][11]['candidates'][0]['score'] = 0.1
        self.assertIsNone(recover(*data)[12]['position'])
        data[1][11]['candidates'][0]['score'] = 0.9
        for row in data[0][13:]:
            row['position'][0] += 70
        self.assertIsNone(recover(*data)[12]['position'])

    def test_separate_run_needs_sustained_motion_and_appearance(self):
        data = scene(range(8, 16))
        for row in data[0][16:]:
            row['track_id'] = 2
        self.assertEqual(recover(*data), data[0])
        for i in range(8, 16):
            data[1][i]['candidates'][0].update(
                x=710, y=550 - abs(i - 11) * 10, sources={'yellow': 0.3, 'near': 0.3})
        out = recover(*data)
        self.assertEqual({row['track_id'] for row in out[8:16]}, {3})
        self.assertEqual((out[7]['track_id'], out[16]['track_id']), (1, 2))
        for i in range(8, 16):
            data[1][i]['candidates'][0]['y'] = 500
        self.assertEqual(recover(*data), data[0])

    def test_motion_compensation_is_resolution_independent(self):
        gaps = [0, 1, 12, 28, 29]
        full = recover(*scene(gaps, dx=12))
        half = recover(*scene(gaps, dx=12, scale=0.5))
        for i in gaps:
            self.assertEqual(full[i]['source'], 'recovered')
            np.testing.assert_allclose(full[i]['position'],
                                       np.array(half[i]['position']) * 2)

    def test_rejects_long_gaps_and_invalid_inputs(self):
        for gaps in (range(30), range(26), range(5, 15)):
            data = scene(gaps)
            self.assertEqual(recover(*data), data[0])
        with self.assertRaises(ValueError):
            recover([], [], [], (720, 1280), float('nan'))
        with self.assertRaises(ValueError):
            recover([], [], [{}], (720, 1280), 30)


if __name__ == '__main__':
    unittest.main()
