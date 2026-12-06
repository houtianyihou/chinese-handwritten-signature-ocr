"""Verify difficult ink and layout cases on synthetic inputs independent of every data split."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from infer import prepare_image
from sig_preprocess import prepare_image_v2


def bounds(array,threshold=242):
    y,x=np.nonzero(array<threshold)
    return None if not len(x) else [int(min(x)),int(min(y)),int(max(x))+1,int(max(y))+1]


def main():
    report={}
    flat=Image.new("L",(50,7),0)
    old,new=prepare_image(flat),prepare_image_v2(flat)
    box=bounds(new)
    assert box and box[3]-box[1]<=10 and box[0]>=8 and new.shape[1]-box[2]>=8
    report["solid_horizontal_ink"]={"source_shape":[7,50],"v1":bounds(old),"v2":box,"canvas_v2":list(new.shape)}
    line=Image.new("L",(430,36),255)
    stroke=ImageDraw.Draw(line)
    for x in range(5,416,28):
        stroke.rectangle((x,3,x+17,32),outline=0,width=2)
        stroke.line((x,17,x+17,17),fill=0,width=2)
    new=prepare_image_v2(line);box=bounds(new)
    assert box[3]-box[1]>=35
    report["long_line"]={"source_aspect":430/36,"v2_ink_height":box[3]-box[1],"canvas_shape":list(new.shape)}
    faint=Image.new("L",(230,65),255);pen=ImageDraw.Draw(faint)
    pen.rectangle((12,16,28,46),outline=230,width=3);pen.rectangle((100,17,126,45),outline=5,width=3)
    pen.rectangle((192,16,210,46),outline=230,width=3)
    v1=prepare_image(faint);v2=prepare_image_v2(faint)
    assert (v2[:,:38]<242).any() and (v2[:,-38:]<242).any() and v2.shape[1]>v1.shape[1]*2
    report["two_faint_outer_glyphs"]={"source_ink":230,"v1_width":v1.shape[1],"v2_width":v2.shape[1],
                                      "retained_both":True}
    noise=faint.copy();ImageDraw.Draw(noise).point((0,0),fill=5)
    assert np.array_equal(prepare_image_v2(noise),v2)
    report["single_corner_speck_removed"]=True
    grad=np.tile(np.linspace(160,245,200,dtype=np.uint8),(60,1))
    grad[15:42,80:84]=80
    transformed=prepare_image_v2(Image.fromarray(grad));box=bounds(transformed)
    assert box is not None and transformed[:,0].min()==255 and transformed[:,-1].min()==255
    report["gradient_photo"]={"background_range":[160,245],"v2_ink_box":box,"white_side_margins":True}
    out=ROOT/"artifacts/sig_v2/stage1_decode/preprocessing_checks.json"
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__=="__main__":
    main()
