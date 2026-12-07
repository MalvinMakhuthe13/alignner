#!/usr/bin/env python3
"""
Offline Alignner affine-feature provenance audit.
Does not modify repository files or production code.
Run from the Alignner repository root:
  python affine_feature_audit.py --dataset ..\\real_photo_tests\\object_01 --keypoint-report ..\\alignner_benchmark\\results\\track-preflight-B-component-trace-20261206\\diagnostics\\collision-4016-26312-visuals\\keypoint-report.json
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, time
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from scipy.spatial import cKDTree

VIEWS = [0,12,14,16,17,18,23,24,25,39]
THRESHOLDS = [0.25,0.5,1.0,2.0,4.0]

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def jsonable(x):
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.floating,)): return float(x)
    if isinstance(x,np.ndarray): return x.tolist()
    return x

def circular_angle(a,b):
    if a < 0 or b < 0: return None
    return abs((a-b+180.0)%360.0-180.0)

def prepare_image(path, feature_max_side):
    img=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if img is None: raise RuntimeError(f"Unreadable image: {path}")
    mask=None
    if img.ndim==2: img=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
    elif img.shape[2]==4:
        mask=img[:,:,3]; img=np.ascontiguousarray(img[:,:,:3])
    if img.dtype!=np.uint8:
        img=cv2.convertScaleAbs(img,alpha=255.0/max(1,int(img.max())))
    h,w=img.shape[:2]
    s=min(1.0,feature_max_side/max(h,w))
    small=cv2.resize(img,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA) if s<1 else img
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    fmask=None
    if mask is not None:
        fm=cv2.resize(mask,(gray.shape[1],gray.shape[0]),interpolation=cv2.INTER_NEAREST) if s<1 else mask
        fmask=cv2.erode((fm>127).astype(np.uint8)*255,np.ones((9,9),np.uint8))
    return img,gray,fmask,s,w,h

def extract_with_provenance(runner, path):
    """Mirror current _features_one/_affine_features while preserving ordering."""
    img,gray,fmask,s,w,h=prepare_image(path,runner.feature_max_side)
    det=runner._detector()
    original_k, original_d=det.detectAndCompute(gray,fmask)
    original_k=list(original_k or [])
    if original_d is None: original_d=np.zeros((0,128),np.float32)
    all_k=list(original_k); all_d=[original_d] if len(original_d) else []
    meta=[]
    for idx,k in enumerate(original_k):
        meta.append(dict(source="original_sift",tilt=None,rotation_deg=None,
                         transformed_xy=None,stage_index=idx))
    if runner.affine and runner.detector_name!="orb":
        H,W=gray.shape
        for tilt,rots in runner._TILTS:
            for phi in rots:
                A=cv2.getRotationMatrix2D((W/2,H/2),phi,1.0)
                c,ss=abs(A[0,0]),abs(A[0,1])
                outW,outH=int(H*ss+W*c),int(H*c+H*0+W*ss)
                A[0,2]+=outW/2-W/2; A[1,2]+=outH/2-H/2
                warped=cv2.warpAffine(gray,A,(outW,outH),flags=cv2.INTER_LINEAR,borderValue=0)
                mask=cv2.warpAffine(fmask if fmask is not None else np.full_like(gray,255),A,(outW,outH),
                                    flags=cv2.INTER_NEAREST,borderValue=0)
                warped=cv2.GaussianBlur(warped,(0,0),sigmaX=0.8*math.sqrt(tilt*tilt-1),sigmaY=0.01)
                wt=max(8,int(round(outW/tilt)))
                resized=cv2.resize(warped,(wt,outH),interpolation=cv2.INTER_AREA)
                mask=cv2.erode(cv2.resize(mask,(wt,outH),interpolation=cv2.INTER_NEAREST),np.ones((5,5),np.uint8))
                k2,d2=det.detectAndCompute(resized,mask)
                if d2 is None or not len(k2): continue
                pts=np.array([k.pt for k in k2],np.float64)
                pts[:,0]*=outW/wt
                Ainv=cv2.invertAffineTransform(A)
                back=pts@Ainv[:,:2].T+Ainv[:,2]
                for j,(kp,(x,y)) in enumerate(zip(k2,back)):
                    if 0<=x<W and 0<=y<H:
                        all_k.append(cv2.KeyPoint(float(x),float(y),kp.size,kp.angle,kp.response,kp.octave))
                        meta.append(dict(source="affine",tilt=float(tilt),rotation_deg=float(phi),
                                         transformed_xy=[float(pts[j,0]),float(pts[j,1])],
                                         stage_index=int(j)))
                ok=(back[:,0]>=0)&(back[:,0]<W)&(back[:,1]>=0)&(back[:,1]<H)
                all_d.append(d2[ok])
    desc=np.vstack(all_d) if all_d else np.zeros((0,128),np.float32)
    # Mirror _spread; retain indices so provenance follows precisely.
    n=len(all_k); budget=runner.max_features*(2 if runner.affine else 1)
    if n>budget:
        gx,gy=16,max(4,round(16*gray.shape[0]/max(1,gray.shape[1])))
        resp=np.array([k.response for k in all_k]); pts=np.array([k.pt for k in all_k])
        cell=(np.minimum(gy-1,(pts[:,1]*gy/gray.shape[0]).astype(int))*gx+
              np.minimum(gx-1,(pts[:,0]*gx/gray.shape[1]).astype(int)))
        quota=max(1,int(budget*0.5)//(gx*gy))
        order=np.lexsort((-resp,cell)); rank=np.empty(n,int); start=0; sc=cell[order]
        for i in range(n):
            if i==0 or sc[i]!=sc[i-1]: start=i
            rank[order[i]]=i-start
        keep=rank<quota; rest=np.where(~keep)[0]; extra=budget-int(keep.sum())
        if extra>0 and len(rest): keep[rest[np.argsort(-resp[rest])[:extra]]]=True
        selected=np.where(keep)[0]
    else: selected=np.arange(n)
    all_k=[all_k[i] for i in selected]; desc=desc[selected]
    meta=[meta[i] for i in selected]
    # RootSIFT exactly as production.
    desc=desc/(np.abs(desc).sum(axis=1,keepdims=True)+1e-7)
    desc=np.sqrt(desc).astype(np.float32)
    pts=np.array([k.pt for k in all_k],np.float64)/s
    # Full-resolution pixel metadata.
    records=[]
    for i,(kp,m) in enumerate(zip(all_k,meta)):
        records.append(dict(index=i,x=float(pts[i,0]),y=float(pts[i,1]),
            size=float(kp.size/s),angle=float(kp.angle),response=float(kp.response),
            octave=int(kp.octave),source=m["source"],tilt=m["tilt"],
            rotation_deg=m["rotation_deg"],transformed_xy=m["transformed_xy"],
            stage_index=m["stage_index"],descriptor=desc[i].astype(float).tolist()))
    return records,pts,desc,img,gray,s

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",required=True)
    ap.add_argument("--keypoint-report",required=True)
    ap.add_argument("--output",default=None)
    ap.add_argument("--max-features",type=int,default=16000)
    ap.add_argument("--feature-max-side",type=int,default=2400)
    args=ap.parse_args()
    repo=Path.cwd()
    sys.path.insert(0,str(repo))
    from src.sfm import IncrementalSfM
    dataset=Path(args.dataset).resolve()
    kpfile=Path(args.keypoint_report).resolve()
    conflicts=json.loads(kpfile.read_text(encoding="utf-8"))
    paths=sorted([p for p in dataset.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png",".tif",".tiff")])
    if len(paths)!=40:
        print(f"WARNING: expected 40 sorted images; found {len(paths)}")
    output=Path(args.output).resolve() if args.output else (repo.parent/"alignner_benchmark"/"results"/time.strftime("affine-audit-%Y%m%d-%H%M%S"))
    output.mkdir(parents=True,exist_ok=False)
    runner=IncrementalSfM(detector="sift",max_features=args.max_features,feature_max_side=args.feature_max_side,
        ratio=.8,min_inliers=30,max_reproj_px=4.,min_tri_angle_deg=1.5,exhaustive_limit=60,
        sequential_window=12,affine=True,guided=True,complete=True)
    manifest=dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"),cwd=str(repo),dataset=str(dataset),
        dataset_count=len(paths),keypoint_report=str(kpfile),keypoint_report_sha256=sha(kpfile),
        sfm_path=str(repo/"src"/"sfm.py"),sfm_sha256=sha(repo/"src"/"sfm.py"),
        branch_note="local branch/status recorded by operator; this script does not run git mutations",
        settings=dict(detector="sift",max_features=args.max_features,feature_max_side=args.feature_max_side,
          affine=True,ratio=.8,min_inliers=30,max_reproj_px=4.,min_tri_angle_deg=1.5))
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    by_view={int(x["view_id"]):x for x in conflicts}
    all_summary=[]; duplicate_rows=[]; conflict_out=[]; contact=[]
    prov_path=output/"feature_provenance.jsonl"
    with prov_path.open("w",encoding="utf-8") as pf:
      for vid in VIEWS:
        if vid>=len(paths): continue
        p=paths[vid]
        rec,pts,desc,img,gray,s=extract_with_provenance(runner,p)
        # Re-run to assess deterministic ordering and descriptor equality.
        rec2,pts2,desc2,_,_,_=extract_with_provenance(runner,p)
        n=min(len(pts),len(pts2))
        exact_coords=bool(pts.shape==pts2.shape and np.array_equal(pts,pts2))
        exact_desc=bool(desc.shape==desc2.shape and np.array_equal(desc,desc2))
        max_coord=float(np.max(np.linalg.norm(pts[:n]-pts2[:n],axis=1))) if n else None
        max_desc=float(np.max(np.abs(desc[:min(len(desc),len(desc2))]-desc2[:min(len(desc),len(desc2))]))) if n else None
        for r in rec:
            r["view_id"]=vid; r["image"]=p.name
            pf.write(json.dumps(r,separators=(",",":"))+"\n")
        tree=cKDTree(pts)
        pair_indices=tree.query_pairs(4.0,output_type="ndarray")
        dist=np.linalg.norm(pts[pair_indices[:,0]]-pts[pair_indices[:,1]],axis=1) if len(pair_indices) else np.array([])
        participating=set()
        for t in THRESHOLDS:
            sel=dist<=t
            pairs=pair_indices[sel]
            for a,b in pairs: participating.update((int(a),int(b)))
            cats=defaultdict(int)
            for a,b in pairs:
                sa,sb=rec[int(a)]["source"],rec[int(b)]["source"]
                if sa=="original_sift" and sb=="original_sift": cats["original_original"]+=1
                elif sa!=sb: cats["original_affine"]+=1
                else: cats["affine_affine"]+=1
            if t==4.0: threshold4cats=dict(cats)
            all_summary.append(dict(view_id=vid,image=p.name,threshold_px=t,pair_count=int(sel.sum()),
                participating_feature_count=len({int(z) for z in pairs.flatten()}) if len(pairs) else 0,
                participating_feature_pct=100*len({int(z) for z in pairs.flatten()})/len(pts) if len(pairs) else 0,
                pair_categories=dict(cats)))
        # Duplicate groups as connected components at 4px; candidate groups, not assertions.
        parent=list(range(len(pts)))
        def find(x):
            while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
            return x
        for a,b in pair_indices:
            ra,rb=find(int(a)),find(int(b))
            if ra!=rb: parent[ra]=rb
        groups=defaultdict(list)
        for i in range(len(pts)): groups[find(i)].append(i)
        for members in groups.values():
            if len(members)<2: continue
            for i in members:
                duplicate_rows.append(dict(view_id=vid,image=p.name,group_size=len(members),feature_index=i,
                    x=pts[i,0],y=pts[i,1],source=rec[i]["source"],tilt=rec[i]["tilt"],rotation_deg=rec[i]["rotation_deg"]))
        # conflict pair coordinate comparison and provenance
        c=by_view.get(vid)
        if c:
            a,b=int(c["keypoint_a"]),int(c["keypoint_b"])
            valid=a<len(pts) and b<len(pts)
            row=dict(view_id=vid,image=p.name,keypoint_a=a,keypoint_b=b,valid_indices=valid,
                recorded_distance_px=c.get("distance_px"),recorded_coordinate_a=c.get("coordinate_a"),
                recorded_coordinate_b=c.get("coordinate_b"),coordinate_verification="not verified against original extraction log")
            if valid:
                ra,rb=rec[a],rec[b]
                row.update(reextracted_coordinate_a=pts[a].tolist(),reextracted_coordinate_b=pts[b].tolist(),
                    distance_reextracted_px=float(np.linalg.norm(pts[a]-pts[b])),
                    coordinate_delta_a_px=float(np.linalg.norm(pts[a]-np.array(c["coordinate_a"]))),
                    coordinate_delta_b_px=float(np.linalg.norm(pts[b]-np.array(c["coordinate_b"]))),
                    source_a=ra["source"],source_b=rb["source"],tilt_a=ra["tilt"],tilt_b=rb["tilt"],
                    rotation_a=ra["rotation_deg"],rotation_b=rb["rotation_deg"],
                    descriptor_l2=float(np.linalg.norm(desc[a]-desc[b])),
                    size_a=ra["size"],size_b=rb["size"],angle_a=ra["angle"],angle_b=rb["angle"],
                    angle_difference_deg=circular_angle(ra["angle"],rb["angle"]),
                    response_a=ra["response"],response_b=rb["response"],
                    octave_a=ra["octave"],octave_b=rb["octave"])
            conflict_out.append(row)
            # image panel with A/B markers at recorded coordinates scaled to original image
            panel=img.copy()
            for idx,col,label in [(a,(0,0,255),"A"),(b,(0,255,0),"B")]:
                if valid:
                    x,y=np.round(pts[idx]).astype(int); cv2.drawMarker(panel,(x,y),col,cv2.MARKER_CROSS,36,4)
                    cv2.putText(panel,label,(x+8,y-8),cv2.FONT_HERSHEY_SIMPLEX,1.0,col,2)
            scale=min(1.0,500/max(panel.shape[:2]))
            panel=cv2.resize(panel,None,fx=scale,fy=scale)
            contact.append((vid,panel))
        print(f"view {vid:02d} {p.name}: {len(pts)} features; repeat coords exact={exact_coords}; desc exact={exact_desc}; max coordinate delta={max_coord}")
    (output/"duplicate_distance_summary.json").write_text(json.dumps(all_summary,indent=2),encoding="utf-8")
    (output/"conflict_pair_provenance.json").write_text(json.dumps(conflict_out,indent=2),encoding="utf-8")
    with (output/"duplicate_groups.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["view_id","image","group_size","feature_index","x","y","source","tilt","rotation_deg"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(duplicate_rows)
    # Contact sheet: original-size crops around each conflicting feature pair.
    thumbs=[]
    for vid,panel in contact:
        thumbs.append(cv2.resize(panel,(500,int(panel.shape[0]*500/panel.shape[1]))))
    if thumbs:
        cellh=max(x.shape[0] for x in thumbs); rows=[]
        for i in range(0,len(thumbs),2):
            left=thumbs[i]; right=thumbs[i+1] if i+1<len(thumbs) else np.zeros_like(left)
            if left.shape[0]<cellh: left=cv2.copyMakeBorder(left,0,cellh-left.shape[0],0,0,cv2.BORDER_CONSTANT)
            if right.shape[0]<cellh: right=cv2.copyMakeBorder(right,0,cellh-right.shape[0],0,0,cv2.BORDER_CONSTANT)
            rows.append(np.hstack([left,right]))
        cv2.imwrite(str(output/"duplicate_keypoints_contact_sheet.jpg"),np.vstack(rows))
    rep=dict(views=len(VIEWS),note="This script compares two instrumented re-extractions. It does not establish equivalence to historical feature indices unless coordinate deltas against the original logs are zero within a stated tolerance.")
    (output/"reproducibility_report.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
    lines=["# Affine Feature Audit","",f"Output: `{output}`","",
      "## Interpretation limits","",
      "- The instrumented implementation mirrors the inspected extraction and spread sequence; provenance is captured at generation time.",
      "- Duplicate groups are spatial candidate groups, not proof of duplicate physical features.",
      "- Historical index identity is not established by equal feature counts. Compare coordinate deltas in `conflict_pair_provenance.json` against original records.",
      "- Descriptor distances are RootSIFT L2 distances.",
      ""]
    (output/"FINAL_REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print("\nOUTPUT:",output)
    print("Review conflict_pair_provenance.json and duplicate_distance_summary.json first.")

if __name__=="__main__": main()
