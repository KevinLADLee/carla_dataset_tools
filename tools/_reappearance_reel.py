"""Render an audited first-visible frame using its original fisheye, instance PNG and HSS scan."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core.instances import instance_ids
from core.recording_index import indexed_file
from tools import _preview_layout as ui
from tools.preview_recording import Stream


def select_returns(segment, used):
    clips = []
    for kind in ('pedestrian', 'vehicle'):
        candidates = [e for e in segment['reappearances'] if e['kind'] == kind]
        # Prefer a compact, clearly visible return and vary subjects or viewpoints between routes.
        def rank(event):
            return (event['first_geometry'] - event['before'] <= 150,
                    (event['target'], event['camera']) not in used,
                    event['matching_probe_pixels'] >= 2,
                    event['complete_hidden_ticks'], event['pixels_on_reappearance'])
        event = max(candidates, key=rank)
        used.add((event['target'], event['camera']))
        clips.append({
            **{key: segment[key] for key in ('name', 'seed', 'recording', 'config_sha256')},
            'kind': 'reappearance', 'event': event,
            'first_frame': max(segment['first_frame'], event['before'] - 16),
            'last_frame': min(segment['last_frame'], event['first_geometry'] + 22),
        })
    return clips


class ReappearanceReplay:
    def __init__(self, run, clip):
        self.event = event = clip['event']
        self.start, self.end = clip['first_frame'], clip['last_frame']
        self.camera = Path(event['camera']).name
        self.lens = self.camera.replace('instance_', 'fisheye_', 1)
        self.primary = next(i for i, stream in enumerate(run.streams) if stream.name == self.lens)
        self.lidar = Stream(run.root / run.actor, 'hss_lidar', 'hss_lidar')
        self.folder = run.root / event['camera']
        with (self.folder / 'camera_info.csv').open() as file:
            self.pinhole = {key: float(value) for key, value in next(csv.DictReader(file)).items()}
        self.fisheye = run.streams[self.primary].metadata['camera_info']
        self.rows = {}
        with (run.root / 'reappearance_frames.csv').open() as file:
            for row in csv.DictReader(file):
                frame = int(row['frame'])
                if (self.start <= frame <= self.end and row['camera'] == event['camera']
                        and row['target'] == event['target']):
                    self.rows[frame] = row
        self.sites = {}
        with (run.root / run.meta['visibility_reference']).open() as file:
            for line in file:
                sample = json.loads(line)
                frame = sample['frame']
                if frame > self.end:
                    break
                if frame >= self.start:
                    rays = sample['cameras'][event['camera']][event['target']]['rays']
                    self.sites[frame] = np.array([r[:2] for r in rays], dtype=float).reshape(-1, 2)
        expected = set(range(self.start, self.end + 1))
        if self.rows.keys() != expected or self.sites.keys() != expected:
            raise ValueError('Missing source frame in the selected visibility evidence')
        for frame in (event['before'], event['first_geometry']):
            row = self.rows[frame]
            if (int(row['actor_id']) != event['actor_id'] or int(row['instance']) != event['instance']
                    or row['geometry'] != 'visible' or int(row['labelled_hits']) < 1):
                raise ValueError(f"Source identity disagrees with the audited event at frame {frame}")

    def mask_detail(self, run, frame):
        path = indexed_file(self.folder, run.indices[frame][self.camera + '_file'], frame, self.camera)
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        ids = instance_ids(raw)
        sites = self.sites[frame]
        h, w = ids.shape
        crop = np.s_[:, :]
        if len(sites):
            span = np.ptp(sites, axis=0)
            height = min(h, max(64, span[1] * 3, span[0] * 3 * 366 / 288))
            width = height * 288 / 366
            x, y = np.clip(sites.mean(axis=0), [width/2, height/2], [w-width/2, h-height/2])
            crop = np.s_[round(y-height/2):round(y+height/2), round(x-width/2):round(x+width/2)]
        # Low-contrast instance context; mint pixels carry the exact previously bound instance code.
        context = (ids[crop].astype(np.uint32) * 23 + raw[crop][:, :, 2].astype(np.uint32) * 31) % 49
        colored = np.uint8(context[:, :, None] + [24, 38, 49])
        colored[ids[crop] == self.event['instance']] = ui.MINT
        return Image.fromarray(colored).resize((288, 366), Image.Resampling.NEAREST)

    def fisheye_aim(self, frame):
        sites = self.sites[frame]
        if not len(sites):
            return None
        ref, lens = self.pinhole, self.fisheye
        u, v = sites.mean(axis=0)
        ray = np.array([[(u+.5-ref['cx'])/ref['fx'], (v+.5-ref['cy'])/ref['fy'], 1.]])
        k = np.array([[lens['fx'], 0, lens['cx']-.5], [0, lens['fy'], lens['cy']-.5], [0., 0., 1.]])
        uv, _ = cv2.fisheye.projectPoints(ray.reshape(1, 1, 3), np.zeros(3), np.zeros(3),
                                          k, np.array(lens['distortion_coeffs']))
        return uv.ravel() / [lens['width'], lens['height']]

    def compose(self, run, i, images):
        event = self.event
        frame = int(run.frames[i]['frame'])
        row = self.rows[frame]
        im = Image.new('RGB', (ui.W, ui.H), ui.BG)
        draw = ImageDraw.Draw(im)
        def text(x, y, value, size=16, color=ui.WHITE, style='mono', anchor='lt'):
            ui.text(draw, x, y, value, size, color, style, anchor)
        state = row['geometry'].upper()
        if not row['instance']:
            state = 'UNBOUND'
        elif frame == event['first_geometry']:
            state = 'FIRST RETURN'
        elif row['geometry'] != 'visible' and int(row['pixels']) > 0:
            state = 'EDGE VISIBLE'
        color = ui.ORANGE if state == 'BLOCKED' else ui.MINT
        text(1410, 15, f"ACTOR {event['actor_id']}   /   INSTANCE {event['instance']}", 19, color, anchor='rt')
        text(1410, 45, ui.clock(run.times[i]-run.times[0]), 33, anchor='rt')
        draw.line((28, 96, 1410, 96), fill=ui.LINE)
        text(28, 109, self.lens.replace('fisheye_', '').replace('_', ' ').upper()+'  /  FISHEYE', style='bold')
        text(532, 109, 'INSTANCE DETAIL', style='bold')
        text(836, 109, 'HSS  /  POINT CLOUD', style='bold')
        im.paste(Image.fromarray(images[self.primary]).resize((488, 366), Image.Resampling.LANCZOS), (28, 137))
        aim = self.fisheye_aim(frame)
        if aim is not None and np.all((aim > .02) & (aim < .98)):
            x, y = np.rint(aim * [488, 366]).astype(int) + [28, 137]
            draw.ellipse((x-8, y-8, x+8, y+8), outline=color, width=2)
        im.paste(self.mask_detail(run, frame), (532, 137))
        points = self.lidar.read(run.indices[frame])
        im.paste(ui.cloud_view(points, (574, 366), .5), (836, 137))
        text(28, 514, event['target'] + '  /  ' + state, color=color)
        text(532, 514, f"{row['pixels']} target pixels", color=ui.MINT)
        text(836, 514, f"{len(points):,} points   /   {event['hss_points_in_box']} in box at first return", color=ui.MUTED)
        for j, stream in enumerate(run.streams):
            x = 28 + j * 233
            im.paste(Image.fromarray(images[j]).resize((218, 164), Image.Resampling.LANCZOS), (x, 551))
            draw.rectangle((x, 551, x+217, 714), outline=color if j == self.primary else ui.LINE, width=2)
            text(x, 722, stream.name.removeprefix('fisheye_').replace('_', ' ').upper(), 14, ui.MUTED)
        width = 1380 / (self.end-self.start+1)
        for key, data in self.rows.items():
            x = 28 + (key-self.start) * width
            shade = ui.MINT if int(data['pixels']) > 0 else ui.ORANGE if data['geometry']=='blocked' else ui.LINE
            draw.rectangle((x, 750, x+width, 756), fill=shade)
        x = 28 + (frame-self.start)*width
        draw.line((x, 745, x, 762), fill=ui.WHITE, width=3)
        text(28, 779, f'WORLD FRAME {frame}', 15)
        text(720, 779, f"FIRST GEOMETRIC RETURN  {event['first_geometry']}", 15, ui.MUTED, anchor='mt')
        text(1410, 779, '20 Hz  /  SIMULATION TIME', 15, anchor='rt')
        return im
