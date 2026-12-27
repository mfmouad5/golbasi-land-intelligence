"""CME434 step 4. Usage: python prepare_spatial_dataset.py ENRICHED_CSV BOUNDARY_GEOJSON FEATURE_POLICY_JSON OUTPUT_DIR"""
import sys,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np,geopandas as gpd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
p,b,pol,o=map(Path,sys.argv[1:]);o.mkdir(parents=True,exist_ok=True)
raw=pd.read_csv(p,dtype=str,keep_default_na=False);assert len(raw)==289 and raw.point_id.is_unique
policy=json.loads(pol.read_text());candidate=policy['baseline'];cat=policy['categorical']
nums=['latitude','longitude','x','y','unit_tl_m2']+[c for c in candidate if c not in cat]
df=raw.copy();df['ilan_no']=raw['İlan No']
for c in nums:df[c]=pd.to_numeric(df[c],errors='raise');assert np.isfinite(df[c]).all()
assert (df.unit_tl_m2>0).all()
boundary=gpd.read_file(b).to_crs(32636)
points=gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(df.x,df.y),crs=32636)
assert points.geometry.intersects(boundary.geometry.union_all()).all()
# Exact repeat positions are collapsed ONLY for autocorrelation (equal weight per location).
sites=df.groupby(['x','y'],sort=True).agg(site_price=('unit_tl_m2','mean'),listing_count=('point_id','size')).reset_index()
sites['site_id']=['S%03d'%(i+1) for i in range(len(sites))]
N=len(sites);xy=sites[['x','y']].to_numpy();D=cdist(xy,xy);np.fill_diagonal(D,np.inf)
rng=np.random.default_rng(434);P=9999
def weights(k):
 W=np.zeros((N,N))
 # stable index tie-break
 ix=np.argsort(D,axis=1,kind='stable')[:,:k]
 W[np.arange(N)[:,None],ix]=1
 W=np.maximum(W,W.T)
 return W/W.sum(axis=1)[:,None]
def global_moran(y,k,seed):
 W=weights(k);z=(y-y.mean())/y.std(ddof=0);I=float(z@(W@z)/(z@z))
 r=np.random.default_rng(seed);perm=np.array([r.permutation(z) for _ in range(P)])
 sim=np.einsum('ij,ij->i',perm,perm@W.T)/(z@z)
 e=-1/(N-1);pval=(1+np.count_nonzero(np.abs(sim-e)>=abs(I-e)))/(P+1)
 return {'k':k,'I':I,'expected_I':e,'p_two_sided':pval,'permutations':P,'mean_permutation':float(sim.mean()),'z_permutation':float((I-sim.mean())/sim.std(ddof=1))},W,z
global_results=[]
for label,y in [('raw_site_mean',sites.site_price.to_numpy()),('log_site_mean',np.log(sites.site_price.to_numpy()))]:
 for k in [4,8,12]:
  res,W,z=global_moran(y,k,434+k);res['target']=label;global_results.append(res)
  if label=='raw_site_mean' and k==8:primaryW=W;primaryz=z
W=primaryW;z=primaryz;lag=W@z;local=z*lag
# Local conditional randomization: preserve focal value; sample other sites without replacement.
lps=[]
for i in range(N):
 others=np.delete(z,i);k=int(np.count_nonzero(W[i]));r=np.random.default_rng(434000+i)
 sim=np.empty(P)
 for t in range(P):sim[t]=z[i]*r.choice(others,size=k,replace=False).mean()
 expected=-z[i]**2/(N-1)
 lps.append((1+np.count_nonzero(np.abs(sim-expected)>=abs(local[i]-expected)))/(P+1))
lps=np.array(lps);order=np.argsort(lps);q=np.empty(N);q[order]=np.minimum(1,np.minimum.accumulate((lps[order]*N/np.arange(1,N+1))[::-1])[::-1])
quad=np.where(z>=0,np.where(lag>=0,'HH','HL'),np.where(lag>=0,'LH','LL'))
sites['local_moran_i']=local;sites['lisa_p']=lps;sites['lisa_q_bh']=q;sites['lisa_quadrant']=quad
sites['lisa_cluster']=np.where(q<=.05,quad,'NS')
sites['lisa_cluster_unadjusted']=np.where(lps<=.05,quad,'NS')
sites['neighbor_count']=(W>0).sum(axis=1)
assert np.isclose(local.mean(),next(t['I'] for t in global_results if t['k']==8 and t['target']=='raw_site_mean'))
# Union-find related listings and whole 5km blocks. Group key excludes unresolved generic COORDINATE_ONLY.
n=len(df);parent=list(range(n))
def find(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
def union(a,b):
 a,b=find(a),find(b)
 if a!=b:parent[b]=a
def unite_keys(keys):
 seen={}
 for i,key in enumerate(keys):
  if key is None:continue
  if key in seen:union(i,seen[key])
  else:seen[key]=i
def norm(s):return str(s).strip().casefold()
def cadastral(nh,ada,par):
 a,b,c=map(norm,(nh,ada,par));return (a,b,c) if all([a,b,c]) else None
unite_keys(list(zip(df.x,df.y)))
unite_keys([cadastral(a,b,c) for a,b,c in zip(df['Mahalle'],df['Ada No'],df['Parsel No'])])
unite_keys([cadastral(a,b,c) if st=='Aktif' else None for a,b,c,st in zip(df['TKGM Mahalle'],df['Ada No'],df['Parsel No'],df['TKGM Durumu'])])
unite_keys([x if x and x!='COORDINATE_ONLY' else None for x in df.parcel_review_group])
roots=[find(i) for i in range(n)];rel={x:f'R{j+1:03d}' for j,x in enumerate(sorted(set(roots)))};df['related_group']=[rel[x] for x in roots]
block=np.floor(df[['x','y']].to_numpy()/5000).astype(int)
df['spatial_block']=[f'B{a}_{b}' for a,b in block];unite_keys(df.spatial_block)
roots=[find(i) for i in range(n)];components=pd.DataFrame({'root':roots,'x':df.x,'y':df.y}).groupby('root').agg(x=('x','mean'),y=('y','mean'),n=('x','size')).reset_index()
# Geographically compact 5 clusters of linked blocks; select among 32 seeds by balance (no prices).
best=None
for seed in range(32):
 km=KMeans(n_clusters=5,n_init=1,random_state=seed).fit(components[['x','y']],sample_weight=components.n)
 sizes=np.bincount(km.labels_,weights=components.n,minlength=5)
 score=np.std(sizes)+50*(sizes.min()<20)
 if best is None or score<best[0]:best=(score,km.labels_,sizes,seed)
components['fold']=best[1]+1;df['cv_fold']=pd.Series(roots).map(dict(zip(components.root,components.fold))).astype(int)
for col in ['related_group','spatial_block']:assert df.groupby(col).cv_fold.nunique().max()==1
# 1 km training exclusion buffer, expand exclusions to entire related groups; every record remains test once.
dd=cdist(df[['x','y']],df[['x','y']]);foldrows=[];roles=[]
for fold in sorted(df.cv_fold.unique()):
 test=df.cv_fold.eq(fold).to_numpy();train=~test
 md=dd[:,test].min(axis=1)
 near=train&(md<1000)
 banned=set(df.loc[near,'related_group']);exclude=train&df.related_group.isin(banned).to_numpy()
 keep=train&~exclude
 assert keep.sum()>0 and md[keep].min()>=1000
 for i in range(n):roles.append((df.point_id.iloc[i],fold,'test' if test[i] else 'buffer_excluded' if exclude[i] else 'train'))
 foldrows.append({'fold':int(fold),'test':int(test.sum()),'train_unbuffered':int(train.sum()),'buffer_excluded':int(exclude.sum()),'train_buffered':int(keep.sum()),'min_train_test_distance_m':float(md[keep].min())})
pd.DataFrame(roles,columns=['point_id','fold','role']).to_csv(o/'cv_fold_roles.csv',index=False)
df=df.merge(sites,on=['x','y'],how='left',validate='many_to_one',sort=False)
assert len(df)==289 and df.point_id.tolist()==raw.point_id.tolist()
sites.to_csv(o/'lisa_sites.csv',index=False)
pd.DataFrame(global_results).to_csv(o/'global_moran_results.csv',index=False)
pd.DataFrame(foldrows).to_csv(o/'cv_fold_summary.csv',index=False)
# Preserve original CSV string content; numeric fields explicitly typed in GIS.
csv=raw.copy()
for c in df.columns:
 if c not in raw:csv[c]=df[c]
csv.to_csv(o/'regression_dataset.csv',index=False,encoding='utf-8-sig',float_format='%.9f')
check=pd.read_csv(o/'regression_dataset.csv',dtype=str,keep_default_na=False)
assert check[raw.columns].equals(raw)
g=gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(df.x,df.y),crs=32636)
# SQLite/GPKG field identifiers are case-insensitive: distinguish the raw source variants.
gpkg_names={c:c for c in df.columns}
for c in ['Latitude','Longitude','Gabari']:gpkg_names[c]='source_'+c
assert len({x.casefold() for x in gpkg_names.values()})==len(gpkg_names)
if (o/'value_points.gpkg').exists():(o/'value_points.gpkg').unlink()
g.rename(columns=gpkg_names).to_file(o/'value_points.gpkg',layer='value_points',driver='GPKG')
siteg=gpd.GeoDataFrame(sites,geometry=gpd.points_from_xy(sites.x,sites.y),crs=32636);siteg.to_file(o/'lisa_sites.gpkg',layer='lisa_sites',driver='GPKG')
# Shapefile DBF names limited to 10 characters. Use deterministic aliases, preserve all attributes.
alias={}
preferred={'point_id':'point_id','unit_tl_m2':'unit_tl_m2','latitude':'latitude','longitude':'longitude','x':'x','y':'y','cv_fold':'cv_fold','lisa_cluster':'lisa_clust','lisa_q_bh':'lisa_q_bh','ilan_no':'ilan_no','local_moran_i':'local_i'}
for i,c in enumerate(df.columns):
 alias[c]=preferred.get(c,f'f{i+1:03d}')
assert len(set(alias.values()))==len(alias)
shp=g.rename(columns=alias);shp.to_file(o/'value_points.shp',driver='ESRI Shapefile',encoding='UTF-8')
pd.DataFrame({'field':list(alias),'shapefile_alias':list(alias.values()),'gpkg_field':[gpkg_names[c] for c in alias]}).to_csv(o/'shapefile_field_map.csv',index=False)
for file in ['value_points.gpkg','value_points.shp']:
 rr=gpd.read_file(o/file)
 assert len(rr)==289 and rr.crs.to_epsg()==32636
 if file.endswith('.shp'):rr=rr.rename(columns={v:k for k,v in alias.items()})
 else:rr=rr.rename(columns={v:k for k,v in gpkg_names.items()})
 assert set(rr.columns)==set(g.columns) and rr.point_id.tolist()==g.point_id.tolist()
 for col in df:
  if pd.api.types.is_numeric_dtype(df[col]):
   assert np.allclose(pd.to_numeric(rr[col]),df[col],equal_nan=True,rtol=1e-10,atol=1e-8),col
  else:assert rr[col].fillna('').astype(str).tolist()==df[col].astype(str).tolist(),col
sites.to_csv(o/'lisa_sites.csv',index=False)
pd.DataFrame(global_results).to_csv(o/'global_moran_results.csv',index=False)
pd.DataFrame(foldrows).to_csv(o/'cv_fold_summary.csv',index=False)
# Maps in projected CRS; district and sample sites only.
colours={'HH':'#b91c32','LL':'#2457a7','HL':'#ee9175','LH':'#80b7e2','NS':'#b6b8bb'}
fig,axs=plt.subplots(1,2,figsize=(10,7),dpi=170)
for ax,key,title in zip(axs,['lisa_cluster_unadjusted','lisa_cluster'],['Unadjusted p ≤ 0.05','BH-adjusted q ≤ 0.05']):
 boundary.boundary.plot(ax=ax,color='#404c52',linewidth=.7)
 for c,color in colours.items():
  s=siteg[siteg[key]==c]
  if len(s):s.plot(ax=ax,color=color,markersize=11,edgecolor='white',linewidth=.18)
 ax.set_title(title,fontsize=10);ax.set_axis_off()
fig.legend(handles=[Line2D([0],[0],marker='o',linestyle='',color=v,label=k,markersize=7) for k,v in colours.items()],loc='lower center',ncol=5)
fig.suptitle('Gölbaşı | Local Moran clusters of unit asking price',fontsize=13);fig.subplots_adjust(bottom=.10,top=.9,wspace=.05);fig.savefig(o/'lisa_cluster_map.png',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(6,7),dpi=170);boundary.boundary.plot(ax=ax,color='#404c52',linewidth=.8)
for f,color in zip(range(1,6),['#0f766e','#b45309','#3b82f6','#a21caf','#d94845']):
 g[g.cv_fold==f].plot(ax=ax,color=color,markersize=15,label=f'Fold {f}',edgecolor='white',linewidth=.2)
ax.legend(loc='lower left');ax.set_title('5 km blocks grouped into five spatial holdouts');ax.set_axis_off();fig.tight_layout();fig.savefig(o/'spatial_folds_map.png',bbox_inches='tight');plt.close(fig)
summary={'listings':n,'unique_sites':N,'duplicates_collapsed_for_statistics_only':n-N,'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'master_columns_preserved':len(raw.columns),'output_columns':len(df.columns),'global_moran':global_results,'lisa_bh_counts':sites.lisa_cluster.value_counts().to_dict(),'lisa_raw_counts':sites.lisa_cluster_unadjusted.value_counts().to_dict(),'lisa_bh_listing_counts':df.lisa_cluster.value_counts().to_dict(),'related_groups':len(rel),'occupied_blocks':df.spatial_block.nunique(),'linked_block_components':len(components),'folds':foldrows,'fold_seed':best[3],'cv_buffer_m':1000}
(o/'spatial_quality_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));print(json.dumps(summary,indent=2))
