"""Synchronize two to five recorded MuJoCo videos at 1x simulation time."""
import argparse
import json
from pathlib import Path
import time

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common.experiment import save_json
from common.go2.base import require_go2_record
from common.go2.geometry import footprint_boundary_clearance
from common.go2.localization import DT


def compose(manifest, output, font_path, title='五静态障碍：神经网络与人工基线',
            footer='已看开发场景；未注入计算延迟；结束画面保持。人工基线独立运行，在线 A* 仅使用已观测障碍。',
            subtitle='同场景／身体／感知　10 Hz 仿真决策　速度上限 0.9 m/s　1 倍仿真速度'):
    started=time.perf_counter()
    items=json.loads(Path(manifest).read_text(encoding='utf-8'))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    fonts={size:ImageFont.truetype(str(font_path),size) for size in (19,21,27,31)}
    panels=[]
    for item in items:
        row=json.loads(Path(item['source']).with_suffix('.json').read_text(encoding='utf-8'))
        require_go2_record(row)
        with np.load(item['source']) as saved:
            a={k:saved[k] for k in ('time','pose','true_speed_mps','command','clearance','tilt','video_time')}
        with np.load(item['audit']) as saved:
            audit={k:saved[k] for k in ('time','collider_gap')}
        cap=cv2.VideoCapture(item['video'])
        assert cap.get(cv2.CAP_PROP_FPS)==25.,'Comparison requires the same recorded frame rate'
        boundary=footprint_boundary_clearance(a['pose'],row['spec']['limits'])
        contacts=[e['physics_time_s'] for e in row['contact_events']]
        panels.append(dict(item=item,row=row,a=a,audit=audit,cap=cap,frame=None,
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),boundary=boundary,
            first_contact=min(contacts) if contacts else None))
    assert len(panels) in (2,3,4,5),'Comparison requires two to five methods'
    columns=len(panels)<=3
    grid_columns=3 if len(panels)==5 else 2
    panel_width,panel_height=(640,960) if columns else (800 if len(panels)==5 else 960,480)
    scene_height=round(panel_width*480/1280)
    canvas_width=640*len(panels) if columns else grid_columns*panel_width
    positions=[(j*640,80) if columns else ((j%grid_columns)*panel_width,80+(j//grid_columns)*480)
               for j in range(len(panels))]
    frames=max(panel['frame_count'] for panel in panels)
    start_time=float(panels[0]['a']['video_time'][0])
    deadline=max(panel['row']['elapsed_s'] for panel in panels)
    writer=imageio.get_writer(str(output),fps=25,codec='libx264',quality=8,
                             macro_block_size=1,ffmpeg_log_level='error')
    colours=[(78,185,235),(225,177,93),(192,145,230),(90,207,160),(240,132,142)]
    try:
        for number in range(frames):
            t=min(deadline,start_time+number/25.)
            canvas=np.zeros((1080,canvas_width,3),dtype=np.uint8);canvas[:]=(17,23,31)
            for j,panel in enumerate(panels):
                # The original end banner spans both cameras; use our own status
                # when splitting the cameras into separate rows.
                if not columns or number<len(panel['a']['video_time']):
                    ok,frame=panel['cap'].read()
                    if ok:panel['frame']=frame
                x,y=positions[j]
                # Identical overview and follow cameras, with no time rescaling.
                if columns:
                    for camera in range(2):
                        scene=cv2.resize(panel['frame'][64:544,camera*640:(camera+1)*640],
                                         (544,408),interpolation=cv2.INTER_AREA)
                        top=y+72+camera*408
                        canvas[top:top+408,x+48:x+592]=cv2.cvtColor(scene,cv2.COLOR_BGR2RGB)
                else:
                    scene=cv2.resize(panel['frame'][64:544],(panel_width,scene_height),interpolation=cv2.INTER_AREA)
                    canvas[y+44:y+44+scene_height,x:x+panel_width]=cv2.cvtColor(scene,cv2.COLOR_BGR2RGB)
            picture=Image.fromarray(canvas);draw=ImageDraw.Draw(picture)
            draw.text((22,8),title,font=fonts[31],fill=(242,245,250))
            draw.text((23,49),f'{subtitle}　t = {t:.2f} s',
                      font=fonts[21],fill=(193,205,222))
            for j,panel in enumerate(panels):
                x,y=positions[j]
                a,row,item=panel['a'],panel['row'],panel['item']
                index=min(len(a['time'])-1,int(np.searchsorted(a['time']+DT,t-1e-8)))
                gap_index=int(np.argmin(abs(panel['audit']['time']-t)))
                gap=float(panel['audit']['collider_gap'][gap_index])
                distance=float(np.linalg.norm(a['pose'][index,:2]-np.asarray(row['spec']['goal'])[:2]))
                passed=sum(e['first_tail_clear_s'] is not None and e['first_tail_clear_s']<=t
                           for e in row['true_object_passages'].values())
                ended=t>=row['elapsed_s']-1e-8
                contact=panel['first_contact'] is not None and t>=panel['first_contact']
                if ended:
                    if row.get('success_mode')=='obstacle_clearance':
                        outcome='安全通过' if row['safe_completed'] else '避障未成功'
                    else:
                        outcome='到达完成' if row['safe_completed'] else '未完成'
                    status=f'{outcome} {row["elapsed_s"]:.2f}s｜画面保持'
                else:status='运行中'
                draw.rectangle((x+1,y,x+panel_width-2,y+panel_height-2),outline=colours[j],width=2)
                draw.text((x+13,y+5),item['label'],font=fonts[27],fill=colours[j])
                status_position=(x+14,y+42) if columns else (x+panel_width-425,y+11)
                draw.text(status_position,status,font=fonts[19],fill=(235,239,244))
                metric_y=y+(892 if columns else 50+scene_height)
                draw.text((x+14,metric_y),f'实速 {a["true_speed_mps"][index]:.3f} m/s　尾部曾越过 {passed}/{len(row["true_object_passages"])}',
                          font=fonts[21],fill=(235,240,246))
                flags='有接触' if contact else '无接触'
                if np.any(panel['boundary'][:index+1]<0.):flags+='／曾越界'
                if np.any(a['tilt'][:index+1]>.35):flags+='／曾过度倾斜'
                draw.text((x+14,metric_y+33),f'{flags}　碰撞体距 {gap:.3f} m　保守包络距 {a["clearance"][index]:.3f} m',
                          font=fonts[19 if columns else 21],fill=(242,154,130) if contact else (189,211,202))
                if len(panels)==5:
                    yaw_column=list(row.get('command_columns',('forward','yaw'))).index('yaw')
                    command=a['command'][index]
                    command_text=f'指令：前进 {command[0]:+.2f} m/s　转向 {command[yaw_column]:+.2f} rad/s'
                    if len(command)==3:command_text+=f'　侧移 {command[1]:+.2f} m/s'
                    draw.text((x+14,metric_y+66),command_text,font=fonts[19],fill=(179,190,207))
            if len(panels)==5:
                notes=('比较口径','同一场景、足式 Go2 身体、1 倍仿真时间',
                       '成功：无碰撞通过障碍区；到达与停止不计',
                       '接触、地图越界、倾斜分别记录',
                       '保守包络小于 5 cm ≠ 实际碰撞',
                       'SEA-Nav 保留原生侧移、CBF 与 50 Hz 策略',
                       '其他四种方法：两维动作、10 Hz 导航',
                       '结束后保持画面；全部失败尾段保留')
                for k,note in enumerate(notes):
                    draw.text((1620,580+50*k),note,font=fonts[27 if k==0 else 21],fill=(193,205,222))
            draw.text((22,1049),footer,
                      font=fonts[19],fill=(179,190,207))
            result=np.asarray(picture)
            writer.append_data(result)
            if number==min(frames//2,round(20.*25)):
                imageio.imwrite(output.with_suffix('.png'),result)
        for _ in range(50):writer.append_data(result)
        imageio.imwrite(output.with_name(output.stem+'_final.png'),result)
    finally:
        writer.close()
        for panel in panels:panel['cap'].release()
    metadata=dict(manifest=str(manifest),output=str(output),fps=25,frames=frames+50,
        playback_speed=1.,shared_simulation_clock=True,start_time_s=start_time,
        ended_panels='Hold final recorded frame, explicitly labelled; never independently rescale time',
        physics_reexecuted=False,render_wall_seconds=time.perf_counter()-started,
        computation_latency_injected=False,layout=('two_columns' if len(panels)==2 else 'three_columns') if columns else ('three_by_two_five_methods' if len(panels)==5 else 'two_by_two'),
        final_still_seconds=2.,title=title,subtitle=subtitle,footer=footer,methods=[panel['item']['label'] for panel in panels])
    save_json(output.with_suffix('.json'),metadata)
    print(output.resolve(),flush=True)
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True,help='Two to five items with source NPZ, rendered video, audit NPZ and label')
    parser.add_argument('--title',default='五静态障碍：神经网络与人工基线')
    parser.add_argument('--subtitle',default='同场景／身体／感知　10 Hz 仿真决策　速度上限 0.9 m/s　1 倍仿真速度')
    parser.add_argument('--footer',default='已看开发场景；未注入计算延迟；结束画面保持。人工基线独立运行，在线 A* 仅使用已观测障碍。')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--font',type=Path,required=True,help='A font containing Chinese glyphs')
    args=parser.parse_args()
    compose(args.manifest,args.output,args.font,args.title,args.footer,args.subtitle)


if __name__=='__main__':main()
