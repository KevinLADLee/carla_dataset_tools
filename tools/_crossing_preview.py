"""Crossing replay composed from six recorded views, the actual HSS cloud and the verified track."""
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from . import _preview_layout as ui
else:
    import _preview_layout as ui


class CrossingReplay:
    def __init__(self, run, lidar):
        if not run.ipm or len(run.streams) != 6:
            raise ValueError('Crossing playback needs the six-camera surround rig')
        self.lidar = lidar
        self.report = json.loads((run.root/'crossing_acceptance.json').read_text())
        self.rows = self.report['frames']
        if (self.report['run'] != run.root.name or self.report['actor'] !=
                run.meta['pedestrians']['actors'][self.report['name']]['actor_id'] or
                len(self.rows) != len(run.frames) or any(r['frame'] != int(f['frame']) or
                abs(r['timestamp']-t)>1e-6 for r,f,t in zip(self.rows,run.frames,run.times))):
            raise ValueError('Crossing evidence does not match the selected recording')
        self.front = next(j for j,s in enumerate(run.streams) if s.name=='fisheye_front')
        self.target_track = np.array([row['target_lidar'][:2] for row in self.rows])
        self.order = sorted(range(len(run.streams)),key=lambda j: round(run.ipm.headings[j]) % 360)

    def compose(self, run, i, images):
        row = self.rows[i]
        im = Image.new('RGB',(ui.W,ui.H),ui.BG)
        d = ImageDraw.Draw(im)
        show = lambda x,y,s,size=16,color=ui.WHITE,style='body': ui.text(d,x,y,s,size,color,style)
        target = self.report['actor']
        time = run.times[i]-run.times[0]
        show(32,20,'TOWN 10 HD     /     PEDESTRIAN CAPTURE',18,ui.MINT,'mono')
        show(30,46,'Crosswalk',49,ui.WHITE,'display')
        phase = 'ARRIVED' if row['arrived'] else 'ON DRIVING LANE' if row['on_lane'] else 'AT ROADSIDE'
        ui.text(d,1406,28,f'WALKER {target}   /   {phase}',18,ui.ORANGE,'mono','rt')
        ui.text(d,1406,56,ui.clock(time),36,ui.WHITE,'mono','rt')
        d.line((32,105,1408,105),fill=ui.LINE)

        show(32,121,'Front fisheye',22,ui.WHITE,'bold')
        show(560,121,'Pedestrian detail',22,ui.WHITE,'bold')
        show(837,121,'Hybrid solid-state LiDAR',22,ui.WHITE,'bold')
        front = images[self.front]
        fh,fw = front.shape[:2]
        source = Image.fromarray(front)
        im.paste(source.resize((512,384),Image.Resampling.LANCZOS),(32,156))
        hull = row['boxes'].get('fisheye_front')
        if hull:
            uv = np.asarray(hull)
            lo,hi = uv.min(axis=0),uv.max(axis=0)
            a,b = np.array([32,156])+lo*[512/fw,384/fh],np.array([32,156])+hi*[512/fw,384/fh]
            d.rectangle((a[0]-2,a[1]-2,b[0]+2,b[1]+2),outline=ui.ORANGE,width=2)
            mx,my = (lo+hi)*.5
            height = max(78.,(hi[1]-lo[1])*2.5)
            width = height*255/384
            crop = source.crop((round(mx-width/2),round(my-height/2),round(mx+width/2),round(my+height/2)))
            im.paste(crop.resize((255,384),Image.Resampling.BICUBIC),(560,156))
        d.rectangle((560,156,814,539),outline=ui.LINE)

        points = self.lidar.read(run.indices[row['frame']])
        # Local HSS x is forward, y left. This baseline parks the rig for the full crossing.
        cloud = np.empty((384,571,3),np.uint8)
        cloud[:]=ui.PANEL
        def pixels(xy):
            return np.rint(np.column_stack([285-xy[:,1]*15,361-xy[:,0]*15])).astype(int)
        for n in range(-15,20,5):
            x = 285-15*n
            cv2.line(cloud,(x,0),(x,383),ui.LINE,1)
        for n in range(0,25,5):
            y = 361-15*n
            cv2.line(cloud,(0,y),(570,y),ui.LINE,1)
        uv = pixels(points[:,:2])
        valid = (uv[:,0]>=0)&(uv[:,0]<571)&(uv[:,1]>=0)&(uv[:,1]<384)
        cloud[uv[valid,1],uv[valid,0]]=ui.MUTED
        track = pixels(self.target_track[:i+1])
        if len(track)>1:
            cv2.polylines(cloud,[track.astype('int32')],False,ui.MINT,2,cv2.LINE_AA)
        hits = row['hss_indices']
        for x,y in uv[hits]:
            cv2.circle(cloud,(x,y),2,ui.ORANGE,-1,cv2.LINE_AA)
        cv2.circle(cloud,tuple(track[-1]),9,ui.MINT,1,cv2.LINE_AA)
        cv2.fillConvexPoly(cloud,np.array([[285,352],[280,365],[290,365]],np.int32),ui.WHITE)
        im.paste(Image.fromarray(cloud),(837,156))
        show(850,166,'FORWARD UP     GRID  5 m',15,ui.WHITE,'mono')
        d.line((850,518,877,518),fill=ui.MINT,width=3)
        show(884,512,'TRACK',14,ui.MINT,'mono')
        d.ellipse((975,515,982,522),fill=ui.ORANGE)
        show(990,512,f'{len(hits)} BOX RETURNS',14,ui.ORANGE,'mono')

        for slot,j in enumerate(self.order):
            x = 33+231*slot
            camera = run.streams[j].name
            show(x,560,camera.removeprefix('fisheye_').replace('_',' ').upper(),15,ui.MUTED,'mono')
            im.paste(Image.fromarray(images[j]).resize((216,162),Image.Resampling.LANCZOS),(x,583))
            if camera in row['boxes']:
                xy = np.array(row['boxes'][camera])*[216/images[j].shape[1],162/images[j].shape[0]]+[x,583]
                d.rectangle((*xy.min(axis=0),*xy.max(axis=0)),outline=ui.ORANGE,width=1)
        d.line((32,764,1408,764),fill=ui.LINE,width=2)
        d.line((32,764,32+round(1376*i/max(1,len(self.rows)-1)),764),fill=ui.MINT,width=3)
        show(32,780,f'FRAME {row["frame"]}    /    RGB × 6  +  HSS',15,ui.WHITE,'mono')
        ui.text(d,1408,780,f'{run.meta["frame_rate"]:g} Hz   /   SIMULATION TIME',15,ui.MUTED,'mono','rt')
        return im
