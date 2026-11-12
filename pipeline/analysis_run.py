# Part of the shared butterfly pipeline; launched by main.py.

feature_status=[]
family_compare={}
all_tree_rows=[]
family_reference=None
method_selection=AGG_METHODS if AGG_METHOD_IDS=='all' else [m for m in AGG_METHODS if m['id'] in AGG_METHOD_IDS]
if not method_selection:raise ValueError('没有选中有效M方法')

for key in MODEL_NAMES:
    folder=RESULT_DIR/key
    features_file=folder/'图块特征.npy'
    if not features_file.exists() or not (folder/'features_finished.json').exists():
        print('跳过未完成训练模型：',key);continue
    print('\n========== 训练后特征聚类：',key,'==========')
    try:
        features=np.load(features_file,mmap_mode='r')
        if len(features)!=len(manifest):raise ValueError('特征行数与manifest不一致')
        meta=manifest.iloc[selected_all].reset_index(drop=True)
        feat=features[selected_all]  
        for method in method_selection:
            mid=method['id']
            mid_dir=folder/'聚类_20方法'/mid
            mid_dir.mkdir(parents=True,exist_ok=True)
            species,sf=agg_one(method,meta,feat)
            fams=[family_of(s) for s in species]
            unknown=[s for s,fam in zip(species,fams) if fam is None]
            if unknown:raise ValueError('未识别科：'+','.join(unknown)+'；请填写FAMILY_OVERRIDES')
            families=sorted(set(fams))
            if len(families)<2:raise ValueError('只包含一个科，无法比较科间')
            members={f:[i for i,x in enumerate(fams) if x==f] for f in families}
            raw=np.stack([sf[members[f]].mean(axis=0) for f in families]);fv=agg_unit(raw)
            columns=[f'feature_{i:04d}' for i in range(sf.shape[1])]
            sp_table=pd.DataFrame(sf,columns=columns);sp_table.insert(0,'family',fams);sp_table.insert(0,'species',species)
            sp_table.to_csv(mid_dir/'各物种特征.csv',index=False,encoding='utf-8-sig')
            fa_table=pd.DataFrame(fv,columns=columns)
            fa_table.insert(0,'n_species',[len(members[f]) for f in families]);fa_table.insert(0,'family',families)
            fa_table.to_csv(mid_dir/'各科特征.csv',index=False,encoding='utf-8-sig')
            if family_reference is None:family_reference=families
            if families!=family_reference:raise AssertionError('不同骨干的科集合不一致')
            
            if ENABLE_SPECIES_TREE and len(species)>=2:
                Sd=squareform(pdist(sf,metric='cosine'))
                save_tree(Sd,species,mid_dir/'物种UPGMA',f'{key} {mid} species tree',
                          draw=mid in PLOT_SPECIES_TREE_METHODS)
            if ENABLE_FAMILY_TREE:
              for distance_mode in FAMILY_DISTANCE:
                  D=1-raw@raw.T if distance_mode=='allpairs' else squareform(pdist(fv,metric='cosine'))
                  D=np.clip((D+D.T)/2,0,2);np.fill_diagonal(D,0)
                  fnames=[f'{f} (n={len(members[f])})' for f in families]
                  draw=(PLOT_FAMILY_TREE_METHODS=='all' or mid in PLOT_FAMILY_TREE_METHODS)
                  save_tree(D,families,mid_dir/distance_mode,f'{key} / {mid} / {distance_mode}',draw=draw,color=FAMILY_COLORS)
                  if mid=='M12' and distance_mode=='allpairs':family_compare[key]=D
                  all_tree_rows.append({'model':key,'method':mid,'distance':distance_mode,'n_species':len(species),
                                        'n_families':len(families),'feature_dim':sf.shape[1],
                                        'mean_family_distance':float(D[np.triu_indices(len(D),1)].mean())})
            if ENABLE_SPECIES_UMAP and mid in UMAP_METHOD_IDS:
                save_umap(sf,fams,['all']*len(species),mid_dir/'物种UMAP.png',f'{key} / {mid} Species UMAP',species)
            if ENABLE_HEATMAP and mid in UMAP_METHOD_IDS:
                draw_heatmap(species,sf,fams,mid_dir/'物种完整维度热图.png',f'{key}/{mid}: {sf.shape[1]} dimensions')
            print(mid,'特征维数=',sf.shape[1], '物种数=',len(species),'科数=',len(families))
        if ENABLE_CHUNK_UMAP and len(selected)>3:
            df=manifest.iloc[selected]
            fam=[family_of(s) for s in df.species]
            if any(f is None for f in fam):raise ValueError('某图块物种所属科未知')
            save_umap(features[selected],fam,df.experiment_split.tolist(),
                      folder/'图块_分科UMAP.png',f'{key} Trained features / chunk UMAP',df.species.tolist())
        feature_status.append({'model':key,'status':'ok','error':''})
    except Exception as exc:
        print('特征分析失败：',key,exc)
        (folder/'FEATURE_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        feature_status.append({'model':key,'status':'failed','error':str(exc)})
        if FAIL_FAST:raise
    finally:
        pd.DataFrame(feature_status).to_csv(RESULT_DIR/'模型聚类状态.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(all_tree_rows).to_csv(RESULT_DIR/'所有聚类树结果.csv',index=False,encoding='utf-8-sig')
        if 'feat' in locals():del feat
        if 'features' in locals():del features
        gc.collect()


if ENABLE_FAMILY_TREE and ENABLE_CONSENSUS_TREE and len(family_compare)>=2:
    models=list(family_compare);upper=np.triu_indices(len(family_reference),1)
    rows=np.array([rankdata(family_compare[m][upper]) for m in models])
    corr=np.corrcoef(rows)
    pd.DataFrame(corr,index=models,columns=models).to_csv(RESULT_DIR/'训练模型科间距离Spearman相关.csv',encoding='utf-8-sig')
    rank_mats=[]
    for m in models:
        x=rankdata(family_compare[m][upper]);x=(x-1)/max(1,len(x)-1)
        D=np.zeros_like(family_compare[m]);D[upper]=x;D[upper[1],upper[0]]=x
        rank_mats.append(D)
    consensus=np.mean(rank_mats,axis=0)
    save_tree(consensus,family_reference,RESULT_DIR/'多模型M12科级共识树','Trained-backbone rank consensus (not phylogenetic)',draw=True,color=FAMILY_COLORS)
print('\n科级实验完成！输出目录：',RESULT_DIR)
