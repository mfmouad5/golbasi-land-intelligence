"""CME434 Step 3.4: offline feature integration, with no record removal.
Run: python integrate_features.py --inputs /path/to/input_folder --output /path/to/new_output
Place the six source files plus boundary in --inputs; see README.md.
Requires numpy, pandas, geopandas, shapely>=2, rasterio, pyogrio.
"""
import argparse, hashlib, json, math, tempfile, zipfile
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from rasterio.windows import from_bounds, Window
from shapely import box, intersection, area

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def run(inp,out):
    out.mkdir(parents=True,exist_ok=True)
    names=['value_points.csv','value_points.geojson','golbasi_boundary.geojson','Golbasi_OSM_Layers.zip','Golbasi_gee_features_30m.tif','Golbasi_gee_coverage_QA_30m.tif','Golbasi_gee_point_means_150m.csv']
    paths={n:inp/n for n in names}
    initial={n:sha(p) for n,p in paths.items()}
    M=pd.read_csv(paths[names[0]],dtype=str,keep_default_na=False)
    P=gpd.read_file(paths[names[1]]).to_crs(32636)
    assert len(M)==len(P)==289 and M.point_id.is_unique and P.point_id.is_unique and set(M.point_id)==set(P.point_id)
    P=P.set_index('point_id').loc[M.point_id].reset_index()
    D=gpd.read_file(paths[names[2]]).to_crs(32636).geometry.union_all()
    assert P.geometry.intersects(D).all()
    F=pd.DataFrame({'point_id':M.point_id})
    osp={}
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        with zipfile.ZipFile(paths[names[3]]) as z:
            manifest=json.loads(z.read('osm_layers/manifest.json'))
            B=D.buffer(manifest['buffer_m'])
            e=P.distance(B.boundary).to_numpy()
            F['osm_query_edge_distance_m']=e
            flags=[]
            for layer,col in [('main_roads','dist_main_road'),('public_transport','dist_transport'),('schools','dist_school'),('hospitals','dist_hospital'),('parks','dist_park'),('water','dist_water'),('centre_candidates','dist_centre')]:
                desc=manifest['layers'][layer]; p=tmp/Path(desc['file']).name
                p.write_bytes(z.read('osm_layers/'+desc['file']))
                g=gpd.read_file(p)
                assert len(g)==desc['count'] and g.crs.to_epsg()==32636 and desc['status']=='downloaded'
                assert g.geometry.notna().all() and (~g.geometry.is_empty).all() and g.geometry.is_valid.all()
                assert not g.duplicated(['element','id']).any()
                if layer=='public_transport':
                    g=g[g.railway!='proposed']; assert len(g)==2680
                if layer=='centre_candidates':
                    g=g[(g.element=='node')&(g.id.astype(str)=='270059039')&(g.name=='Gölbaşı')]
                    assert len(g)==1 and g.geometry.within(D).all()
                dist=P.geometry.apply(lambda x:g.geometry.distance(x).min()).to_numpy()
                assert np.isfinite(dist).all() and (dist>=0).all()
                F[col]=dist
                f=dist>e
                if layer!='centre_candidates':
                    flag='osm_boundary_uncertain_'+layer; F[flag]=f;flags.append(flag)
                osp[col]={'used_objects':len(g),'min':float(dist.min()),'median':float(np.median(dist)),'max':float(dist.max()),'boundary_flags':int(f.sum()) if layer!='centre_candidates' else None}
            F['osm_boundary_uncertain_any']=F[flags].any(axis=1)
    bands=['ndvi','ndbi','mndwi','ntl','elevation','slope','builtup_share','tree_share','crop_share','builtup_change']
    gee=pd.read_csv(paths[names[6]]).set_index('point_id')
    assert gee.index.is_unique and set(gee.index)==set(M.point_id) and list(gee.columns)==bands
    gee=gee.loc[M.point_id]
    vals=[]; covers=[]; qmeans=[]
    with rasterio.open(paths[names[4]]) as r, rasterio.open(paths[names[5]]) as q:
        assert r.crs.to_epsg()==32636 and q.crs==r.crs and r.transform==q.transform and r.shape==q.shape
        assert r.res==(30,30) and list(r.descriptions)==bands and r.nodata==q.nodata==-9999
        assert list(q.descriptions)==['s2_min_valid_granules','viirs_clear_observations']
        for point in P.geometry:
            buf=point.buffer(150,quad_segs=64)
            w=from_bounds(*buf.bounds,transform=r.transform)
            c0=math.floor(w.col_off); t0=math.floor(w.row_off); c1=math.ceil(w.col_off+w.width); t1=math.ceil(w.row_off+w.height)
            assert c0>=0 and t0>=0 and c1<=r.width and t1<=r.height
            win=Window(c0,t0,c1-c0,t1-t0)
            cols,rows=np.meshgrid(np.arange(c0,c1),np.arange(t0,t1))
            x=r.transform.c+cols*30; y=r.transform.f-rows*30
            weights=area(intersection(box(x,y-30,x+30,y),buf))
            def reduce(src):
                values=[];coverage=[]
                for a in src.read(window=win,masked=True):
                    valid=~np.ma.getmaskarray(a)&np.isfinite(a.data)
                    ww=weights*valid
                    values.append(np.sum(np.where(valid,a.data,0)*ww)/ww.sum() if ww.sum() else np.nan)
                    coverage.append(ww.sum()/weights.sum())
                return values,coverage
            v,c=reduce(r); qq,_=reduce(q)
            vals.append(v);covers.append(c);qmeans.append(qq)
    local=pd.DataFrame(vals,columns=bands,index=gee.index)
    cv=pd.DataFrame(covers,columns=bands,index=gee.index)
    QA=pd.DataFrame(qmeans,columns=['gee_qa_s2_mean_valid_granules','gee_qa_viirs_mean_clear_observations'])
    assert np.isfinite(local).all().all() and not gee.isna().any().any()
    cross={}
    for col in bands:
        F[col]=local[col].to_numpy()
        F['gee_valid_fraction_'+col]=cv[col].to_numpy()
        absdiff=(local[col]-gee[col]).abs()
        cross[col]={'min':float(local[col].min()),'median':float(local[col].median()),'max':float(local[col].max()),'min_valid_fraction':float(cv[col].min()),'mae_vs_gee':float(absdiff.mean()),'max_abs_diff_vs_gee':float(absdiff.max()),'pearson_r_vs_gee':float(local[col].corr(gee[col]))}
    F['gee_min_valid_fraction']=cv.min(axis=1).to_numpy()
    for col in QA:F[col]=QA[col]
    # Do not invent a height for Serbest; keep the categorical source token
    # as one candidate feature and provide an optional numeric helper.
    F['zoning']=M['İmar Durumu']; F['emsal']=pd.to_numeric(M['Kaks (Emsal)'],errors='raise')
    F['gabari']=M['Gabari']; F['parcel_area_m2']=pd.to_numeric(M['m²'],errors='raise')
    F['title_status']=M['Tapu Durumu']
    F['gabari_m']=pd.to_numeric(M['Gabari'],errors='coerce')
    F['gabari_unrestricted']=M['Gabari'].eq('Serbest')
    assert F['gabari_m'].isna().equals(F.gabari_unrestricted)
    assert (F.parcel_area_m2>0).all() and (F.emsal>=0).all()
    predictors=['zoning','emsal','gabari','parcel_area_m2','title_status']+bands+list(osp)
    assert len(predictors)==22 and len(set(M.columns)&set(F.columns))==1
    assert not F[predictors].isna().any().any() and not F[predictors].eq('').any().any()
    merged=M.merge(F,on='point_id',validate='one_to_one',sort=False)
    assert merged[M.columns].equals(M)
    target=pd.to_numeric(M.unit_tl_m2,errors='raise')
    assert np.isfinite(target).all() and (target>0).all()
    dest=out/'Golbasi_Enriched_Features_PRIVATE.csv'
    merged.to_csv(dest,index=False,encoding='utf-8-sig',float_format='%.9f')
    assert pd.read_csv(dest,dtype=str,keep_default_na=False)[M.columns].equals(M)
    # Selected feature view excludes raw IDs, URL, prices beyond unit-price target, and quality predictors.
    candidate=merged[['point_id','latitude','longitude','x','y','unit_tl_m2']+predictors].copy()
    candidate.to_csv(out/'candidate_features_PRIVATE.csv',index=False,float_format='%.9f')
    F.to_csv(out/'derived_features_and_qa.csv',index=False,float_format='%.9f')
    assert initial=={n:sha(p) for n,p in paths.items()}
    stats={'rows':len(merged),'columns':len(merged.columns),'preserved_original_columns':len(M.columns),'candidate_predictor_count':len(predictors),'candidate_predictors':predictors,'missing_candidate_values':int(F[predictors].isna().sum().sum()),'gabari_numeric_missing_serbest':int(F.gabari_m.isna().sum()),'osm_boundary_uncertain_distinct':int(F.osm_boundary_uncertain_any.sum()),'osm':osp,'gee':cross,'source_sha256':initial,'minimum_point_buffer_coverage':float(cv.min().min()),'source_manifest':manifest,'predictor_policy':'22 candidate raw features. Gabari retained as categorical token; numeric helper missing for Serbest. QA/flags not automatic ML predictors. No record exclusion, imputation, or model fitting.'}
    (out/'quality_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in stats.items() if k not in ['source_sha256','source_manifest']},indent=1))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inputs',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    a=parser.parse_args();run(a.inputs,a.output)
