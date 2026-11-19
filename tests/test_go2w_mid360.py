"""Synthetic ROS-shaped messages; no robot or ROS graph required."""
import io
import json
from pathlib import Path
import unittest
from types import SimpleNamespace as NS

import numpy as np

from common.go2w_capture import Collector, site_report
from common.go2w_input_check import InputCheck
from common.go2w_mid360 import body_from_odom_child, decode_cloud, odometry, rotate, validate_site
from channel_competition.go2w_shadow import Go2WShadow, replay


def quat(yaw):
    return np.array([0., 0., np.sin(yaw/2), np.cos(yaw/2)])


def header(t, frame):
    ns = round(t * 1e9)
    return NS(frame_id=frame, stamp=NS(sec=ns//10**9, nanosec=ns%10**9))


def body(t):
    return np.array([.5*(t-10), 0., .4]), quat((t-10)*.9)


def odom_message(t):
    p, q = body(t)
    return NS(header=header(t, 'odom'), child_frame_id='base',
              pose=NS(pose=NS(position=NS(x=p[0], y=p[1], z=p[2]), orientation=NS(**dict(zip('xyzw',q)))),
                      covariance=[0.]*35 + [.01]),
              twist=NS(twist=NS(linear=NS(x=.5), angular=NS(z=.9))))


def site():
    return dict(odom_topic='/example/odom', cloud_topic='/example/lidar', body_frame='base', world_frame='odom',
                odom_child_frame='base', body_from_odom_child_xyz_xyzw=None, twist_source='odometry',
                cloud_frame='laser', cloud_format='livox_custom', body_from_cloud_xyz_xyzw=[.18, 0, .12, *quat(.35)],
                field_in_world_xy_yaw=[.4, -.2, np.pi/2], goal_field_xy_m=[4.,0.],
                limits_field_xmin_xmax_ymin_ymax_m=[-3.,5.,-4.,4.], obstacle_z_world_min_max_m=[.1,.7],
                self_body_xmin_xmax_ymin_ymax_m=[-.4,.4,-.25,.25], box_measurement_std_m=.07,
                heading_std_if_unreported_rad=None)


def scan(t, settings):
    mount = np.array(settings['body_from_cloud_xyz_xyzw'])
    points = []
    for j, (y, offset) in enumerate(zip(np.linspace(-.49,.49,43), np.linspace(0,.08,43))):
        p, q = body(t+offset)
        world = [2.25, y, .45] if j > 1 else ([2.25, y, 0.] if j == 0 else p)
        b = rotate(q*[-1,-1,-1,1], world-p)
        xyz = rotate(mount[3:]*[-1,-1,-1,1], b-mount[:3])
        points.append(NS(x=xyz[0], y=xyz[1], z=xyz[2], offset_time=round(offset*1e9)))
    return NS(header=header(t,'laser'), timebase=round(t*1e9), points=points)


class Mid360Tests(unittest.TestCase):
    def test_site_report_keeps_missing_field_measurements_visible(self):
        profile = Path(__file__).resolve().parents[1] / 'common' / 'go2w_orin_mid360.json'
        settings = json.loads(profile.read_text(encoding='utf-8'))
        incomplete = site_report(settings)
        self.assertFalse(incomplete['site_valid'])
        self.assertEqual(len(incomplete['missing']), 8)
        self.assertIn('body_from_cloud_xyz_xyzw', incomplete['missing'])
        for name in incomplete['missing']:
            settings[name] = site()[name]
        complete = site_report(settings)
        self.assertTrue(complete['site_valid'])
        np.testing.assert_allclose(complete['body_from_odom_child_xyz_xyzw'], body_from_odom_child(settings))
        settings['body_from_cloud_xyz_xyzw'][-1] = 0.
        self.assertFalse(site_report(settings)['site_valid'])

    def test_orin_wire_and_batched_odometry(self):
        settings = dict(site(), cloud_format='livox_pointcloud2', point_time_field='offset_time',
                        max_odom_gap_s=.25, odom_endpoint_tolerance_s=.00005)
        dtype = np.dtype(dict(names=['x','y','z','offset_time'], formats=['<f4','<f4','<f4','<u4'],
                              offsets=[0,4,8,18], itemsize=22))
        data = np.zeros(5,dtype)
        data['x'], data['y'], data['z'] = 1., np.linspace(-.24,.24,5), .1
        data['offset_time'] = np.linspace(0,100010000,5).astype('uint32')
        msg = NS(fields=[NS(name=n,offset=dtype.fields[n][1],datatype=6 if n=='offset_time' else 7)
                         for n in dtype.names], width=5,height=1,point_step=22,row_step=110,
                 is_bigendian=False,data=data.tobytes())
        output = io.StringIO()
        now = 10.
        collector = Collector(settings,output,lambda:now)
        check = InputCheck(settings,lambda:now)
        for kind,t,now in [('odom',10.,10.04),('cloud',10.,10.101),('cloud',10.1,10.201),('odom',10.2,10.24)]:
            if kind == 'cloud':
                msg.header = header(t,'laser')
                item = msg
            else:
                item = odom_message(t)
            collector.receive(kind,item)
            check.receive(kind,item)
        rows = [json.loads(line) for line in output.getvalue().splitlines()][1:]
        self.assertEqual([r['policy_tick'] for r in rows], [False,True])
        self.assertAlmostEqual(rows[-1]['cloud_s'],10.20001)
        report = check.summary()
        self.assertTrue(report['transport_ok'])
        self.assertEqual(report['paired_scans'],2)
        self.assertAlmostEqual(report['max_odom_gap_s'], .20)
        self.assertAlmostEqual(report['max_paired_scan_age_s'], .24)
        self.assertAlmostEqual(report['arrival_age_range_s']['cloud'][0], .101)
        shadow = Go2WShadow(settings,'cross-v25',0)
        self.assertIsNone(shadow.frame(rows[0]))
        self.assertIsNotNone(shadow.frame(rows[1]))
        # An actual 1 ms overshoot must wait for more odometry.
        check.clouds = [(10.1,10.201,10.205,5)]
        self.assertEqual(check.summary()['paired_scans'],0)
        self.assertFalse(InputCheck(settings,lambda:now).summary()['transport_ok'])
        now = 9.
        future = InputCheck(settings, lambda: now)
        future.receive('odom', odom_message(10.))
        report = future.summary()
        self.assertFalse(report['transport_ok'])
        self.assertEqual(report['arrival_age_range_s']['odom'], [-1., -1.])

    def test_mount_composition_from_lidar_measurement_and_lio_calibration(self):
        settings = dict(site(), twist_source='pose_difference', odom_child_frame='laser',
                        body_from_cloud_xyz_xyzw=[.2,.1,.5,*quat(.6)],
                        odom_child_from_cloud_xyz_xyzw=[-.011,-.02329,.04412,*quat(.2)])
        validate_site(settings)
        b_i = body_from_odom_child(settings)
        p_l = np.array([.7,-.2,.3])
        p_i = rotate(quat(.2),p_l)+[-.011,-.02329,.04412]
        np.testing.assert_allclose(rotate(b_i[3:],p_i)+b_i[:3], rotate(quat(.6),p_l)+[.2,.1,.5])

    def test_deskew_field_alignment_and_frozen_replay(self):
        settings = site()
        validate_site(settings)
        output = io.StringIO()
        now = 10.
        collector = Collector(settings, output, lambda: now)
        for tick in range(32):
            now = 10+tick*.02
            collector.receive('odom', odom_message(now))
            if tick%5 == 4:
                collector.receive('cloud', scan(now-.08, settings))
        rows = [json.loads(line) for line in output.getvalue().splitlines()][1:]
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(row['kind'], 'frame')
            self.assertEqual(row['retained_points'], 41)
            self.assertEqual(len(row['boxes']), 1)
            box = row['boxes'][0]
            np.testing.assert_allclose(box['center'], [.2,-1.85], atol=.065)
            np.testing.assert_allclose(box['half_size'], [.5,.05], atol=.055)
            self.assertLess(abs(np.sin(box['yaw'])), .03)
        for profile in ('cross-v25','static-v21','mixed-v15','wheel-v9'):
            predictions = io.StringIO()
            stats = replay(io.StringIO(output.getvalue()), predictions, profile, 7)
            results = [json.loads(line) for line in predictions.getvalue().splitlines()][1:]
            self.assertEqual(stats, dict(frames=6, proposals=6, drops=0))
            self.assertEqual(len(results[0]['ego']), 13)
            self.assertEqual(np.shape(results[0]['objects']), (8,12))
            self.assertEqual(results[-1]['slot_ids'], [0])
            np.testing.assert_allclose(results[-1]['objects'][0][2:4], [0.,0.], atol=.04)
            np.testing.assert_allclose(results[1]['ego'][6:8],
                [results[0]['forward_mps']/.75, results[0]['yaw_rate_rps']/1.1], atol=1e-6)

    def test_pointcloud2_absolute_ns_padding_and_invalid_time(self):
        settings = dict(site(), cloud_format='livox_pointcloud2')
        dtype = np.dtype(dict(names=['x','y','z','timestamp'], formats=['>f4','>f4','>f4','>f8'],
                              offsets=[0,4,8,16], itemsize=24))
        buf = bytearray(2 * 30)
        data = np.ndarray((2,1), dtype, buffer=buf, strides=(30,24))
        data['x'] = 2.5
        data['timestamp'][:,0] = [10e9,10.1e9]
        msg = NS(header=header(10.,'laser'), fields=[NS(name=n,offset=dtype.fields[n][1],datatype=8 if n=='timestamp' else 7)
                 for n in dtype.names], width=1,height=2,point_step=24,row_step=30,is_bigendian=True,data=buf)
        xyz, times = decode_cloud(msg, settings)
        np.testing.assert_allclose(xyz[:,0], 2.5)
        np.testing.assert_allclose(times, [10.,10.1])
        data['timestamp'][:,0] = [0., .1]
        with self.assertRaisesRegex(ValueError, 'stamps'):
            decode_cloud(msg, settings)

    def test_child_pose_conversion_velocity_and_missing_covariance(self):
        from common.go2w_mid360 import field_frame
        settings = dict(site(), twist_source='pose_difference', odom_child_frame='imu',
                        body_from_odom_child_xyz_xyzw=[.3,0.,0.,*quat(.4)])
        validate_site(settings)
        history = []
        for t in np.linspace(10.,10.1,6):
            message = odom_message(t)
            message.child_frame_id = 'imu'
            p,q = body(t)
            child = p+rotate(q,np.array([.3,0.,0.]))
            message.pose.pose.position = NS(**dict(zip('xyz',child)))
            message.pose.pose.orientation = NS(**dict(zip('xyzw',quat((t-10)*.9+.4))))
            sample = odometry(message,settings)
            np.testing.assert_allclose(sample[1], p, atol=1e-8)
            np.testing.assert_allclose(sample[2], q, atol=1e-8)
            history.append(sample)
        xyz, times = decode_cloud(scan(10.,settings),settings)
        frame = field_frame(xyz,times,history,settings,10.1)
        np.testing.assert_allclose(frame['twist'], [.5,.9], atol=.003)
        message.pose.covariance[35] = 0.
        with self.assertRaisesRegex(ValueError,'variance'):
            odometry(message,settings)
        with self.assertRaisesRegex(ValueError,'Stale'):
            field_frame(xyz,times,history,settings,12.)

    def test_empty_scan_differs_from_occlusion_and_stream_loss(self):
        settings = site()
        empty = NS(header=header(10.,'laser'), timebase=10**10, points=[])
        with self.assertRaisesRegex(ValueError,'Empty'):
            decode_cloud(empty,settings)
        shadow = Go2WShadow(settings,'static-v21',0)
        for i in range(19):
            t = 10+i*.1
            boxes = [dict(center=[1.+i*.05,0.], half_size=[.3,.1], yaw=0.)] if i < 6 else []
            frame = dict(stamp_s=t, odom_s=t, cloud_start_s=t-.08, cloud_s=t, pose=[0.,0.,0.],
                         twist=[0.,0.], yaw_variance=.01, points=100, retained_points=10 if boxes else 0, boxes=boxes)
            row = shadow.frame(frame)
            if i == 5:
                self.assertGreater(row['objects'][0][2], .15)
            if i == 6:
                self.assertAlmostEqual(row['objects'][0][5], .05)
        self.assertEqual(row['slot_ids'], [])
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            shadow.frame(dict(frame, stamp_s=15., odom_s=15., cloud_start_s=15., cloud_s=15.))

    def test_registered_scan_uses_world_points_once(self):
        from common.go2w_mid360 import field_frame
        settings = dict(site(), cloud_format='registered', cloud_frame='odom', body_from_cloud_xyz_xyzw=None)
        validate_site(settings)
        xyz = np.array([[2.25,y,.45] for y in np.linspace(-.49,.49,30)], dtype='<f4')
        msg = NS(header=header(10.18,'odom'), fields=[NS(name=n,offset=4*i,datatype=7) for i,n in enumerate('xyz')],
                 width=len(xyz),height=1,point_step=12,row_step=xyz.nbytes,is_bigendian=False,data=xyz.tobytes())
        points,times = decode_cloud(msg,settings)
        history = [odometry(odom_message(t),settings) for t in (10.12,10.16,10.20)]
        frame = field_frame(points, times, history, settings, 10.20)
        np.testing.assert_allclose(frame['boxes'][0]['center'], [.2,-1.85], atol=.055)


if __name__ == '__main__':
    unittest.main()
