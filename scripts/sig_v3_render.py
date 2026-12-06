"""Render writer-matched names on a 48 px canvas with explicit geometry provenance."""
import numpy as np
from PIL import Image,ImageDraw
from sig_v2_glyphs import attachment_point

GAPS={"compact":(-5,-1),"normal":(0,10),"wide":(8,20),"plain":(1,5)}
def render_word(text,glyphs,rng,layout):
    signature=layout!="plain"
    gaps=[rng.randint(*GAPS[layout]) for _ in range(len(text)-1)]
    tilt=rng.randint(-4,4) if signature else rng.randint(-1,1)
    starts=[];pieces=[];stretch=[];offsets=[];x=7
    for i,c in enumerate(text):
        im,off=glyphs.original(c,rng)
        height=rng.randint(36,44) if signature and i==0 else rng.randint(30,41) if signature else rng.randint(34,41)
        scale=min(height/im.height,56/im.width)
        sx=rng.uniform(1.15,1.45) if layout=="wide" else 1.
        w=max(1,round(im.width*scale*sx));h=max(1,round(im.height*scale))
        a=np.asarray(im.resize((w,h),Image.Resampling.LANCZOS))
        y=max(1,min(47-h,44+round(tilt*(i/max(1,len(text)-1)-.5))-h))
        starts.append((x,y));pieces.append(a);stretch.append(round(sx,6));offsets.append(off)
        if i<len(gaps):x+=max(2,w+gaps[i])
    W=max(x+a.shape[1] for (x,y),a in zip(starts,pieces))+7
    src=np.full((48,W),255,np.uint8)
    for (x,y),a in zip(starts,pieces):
        rect=src[y:y+a.shape[0],x:x+a.shape[1]]
        np.minimum(rect,a,out=rect)
    connections=0
    if layout in ("compact","normal") and len(text)>1 and rng.random()<.35:
        overlay=Image.new("L",(3*W,144),255);draw=ImageDraw.Draw(overlay)
        for i in rng.sample(range(len(text)-1),rng.randint(1,len(text)-1)):
            p=attachment_point(pieces[i],True);q=attachment_point(pieces[i+1],False)
            if p is None or q is None:continue
            x,y=starts[i];nx,ny=starts[i+1]
            x0,y0=x+p[0],y+p[1];x1,y1=nx+q[0],ny+q[1]
            draw.line([(3*x0,3*y0),(round(1.5*(x0+x1)),round(1.5*(y0+y1)+rng.uniform(-6,6))),(3*x1,3*y1)],
                      fill=rng.randint(90,170),width=3*rng.randint(1,2),joint="curve")
            connections+=1
        np.minimum(src,np.asarray(overlay.resize((W,48),Image.Resampling.LANCZOS)),out=src)
    return Image.fromarray(src),offsets,{"layout":layout,"gaps":gaps,"glyph_x_scale":stretch,
                                       "baseline_delta":tilt,"bridges":connections}
