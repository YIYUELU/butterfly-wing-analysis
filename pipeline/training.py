# Part of the shared butterfly pipeline; launched by main.py.

def save_test_reports(folder,prob):
    table=manifest.copy()
    table['prediction_label']=np.argmax(prob,axis=1)
    table['prediction_species']=[CLASSES[int(i)] for i in table.prediction_label]
    table['confidence']=np.max(prob,axis=1)
    test=table.experiment_split=='test'
    yy=table.loc[test,'label'].astype(int).to_numpy()
    pp=table.loc[test,'prediction_label'].astype(int).to_numpy()
    output={ 'test_accuracy':float(accuracy_score(yy,pp)),
             'test_macro_f1':float(f1_score(yy,pp,labels=list(range(len(CLASSES))),average='macro',zero_division=0)),
             'test_weighted_f1':float(f1_score(yy,pp,labels=list(range(len(CLASSES))),average='weighted',zero_division=0)),
             'test_n_chunks':int(len(yy)) }
    table.loc[test].to_csv(folder/'测试集图块预测.csv',index=False,encoding='utf-8-sig')
    
    species_rows=[]
    for k,sp in enumerate(CLASSES):
        item={'species':sp}
        for spl in ('train','test'):
            part=table[table.experiment_split.eq(spl)&table.label.eq(k)]
            item[f'{spl}_n']=len(part)
            item[f'{spl}_accuracy']=float((part.prediction_label==k).mean()) if len(part) else np.nan
        species_rows.append(item)
    pd.DataFrame(species_rows).to_csv(folder/'每物种_训练测试准确率.csv',index=False,encoding='utf-8-sig')
    report=classification_report(yy,pp,labels=list(range(len(CLASSES))),target_names=CLASSES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(folder/'测试集每物种precision_recall_f1.csv',encoding='utf-8-sig')
    counts=pd.DataFrame({'species':CLASSES,'n_test':[int((yy==k).sum()) for k in range(len(CLASSES))],
                         'test_accuracy':[float((pp[yy==k]==k).mean()) if np.any(yy==k) else np.nan for k in range(len(CLASSES))]})
    counts.to_csv(folder/'每物种测试准确率.csv',index=False,encoding='utf-8-sig')
    cm=confusion_matrix(yy,pp,labels=list(range(len(CLASSES))))
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(folder/'测试集混淆矩阵.csv',encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(max(9,min(28,len(CLASSES)*0.20)),max(8,min(28,len(CLASSES)*0.20))))
    ax.imshow(cm,cmap='Blues');ax.set(title='Test confusion matrix',xlabel='Predicted',ylabel='True')
    if len(CLASSES)<=35:
        ax.set_xticks(range(len(CLASSES)),CLASSES,rotation=90,fontsize=6)
        ax.set_yticks(range(len(CLASSES)),CLASSES,fontsize=6)
    fig.tight_layout();fig.savefig(folder/'测试集混淆矩阵.png',dpi=150);plt.close(fig)
    
    for unit in ('image_id','subject_id'):
        test_indices=np.flatnonzero(test.to_numpy())
        group_pred=[]
        for ident,local_ix in table.iloc[test_indices].groupby(unit).indices.items():
            real_indices=test_indices[np.asarray(local_ix)]
            y0=table.iloc[real_indices[0]]
            if not np.all(table.iloc[real_indices].label.to_numpy()==y0.label):
                raise AssertionError('同一原图/个体存在不同物种标签')
            pr=np.asarray(prob[real_indices]).mean(axis=0)
            group_pred.append({'id':ident,'species':y0.species,'label':int(y0.label),
                               'prediction':int(pr.argmax()),'confidence':float(pr.max()),'n_chunks':len(real_indices)})
        g=pd.DataFrame(group_pred)
        g.to_csv(folder/f'测试集_{unit}_预测.csv',index=False,encoding='utf-8-sig')
        output[f'test_{unit}_accuracy']=float((g.label==g.prediction).mean())
        output[f'test_{unit}_macro_f1']=float(f1_score(g.label,g.prediction,labels=list(range(len(CLASSES))),average='macro',zero_division=0))
        output[f'test_n_{unit}']=int(len(g))
    return output

# ============================================================

# ============================================================
from matplotlib import cm as _cam_cm
import torch.nn.functional as _cam_F

def _cam_target_layer(model, model_name):
    if model_name == 'ResNet50':
        return model.layer4
    if model_name == 'DenseNet121':
        return model.features
    if model_name in ('EfficientNetB0', 'MobileNetV3'):
        return model.blocks[-1]
    if model_name in ('ConvNeXtTiny','ConvNeXtSmall','ConvNeXtBase'):
        return model.stages[-1]
    raise NotImplementedError(
        f'{model_name}没有配置经过核实的4D空间特征层；'
        '当前Grad-CAM仅支持ResNet50/DenseNet121/EfficientNetB0/MobileNetV3/ConvNeXtTiny/ConvNeXtSmall/ConvNeXtBase。'
        '其他Transformer/MLP模型不生成伪热图。'
    )

def _cam_single(model, model_name, norm_img, mean, std, true_index=None,
                target_mode='predicted'):
    layer = _cam_target_layer(model, model_name)
    saved = {}
    def hook(_module, _input, output):
        if not torch.is_tensor(output) or output.ndim != 4:
            raise RuntimeError('选中CAM层不是[B,C,H,W]四维空间特征')
        saved['activation'] = output
        output.register_hook(lambda grad: saved.__setitem__('grad', grad))
    h = layer.register_forward_hook(hook)
    try:
        model.eval()
        with torch.enable_grad():
            x=norm_img.unsqueeze(0).to(next(model.parameters()).device).detach()
            x.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits=model(x)
            pred=int(logits.argmax(dim=1).item())
            idx = int(true_index) if target_mode=='true' and true_index is not None else pred
            if idx < 0 or idx >= logits.shape[1]:
                raise ValueError('CAM目标类别不在checkpoint分类头范围内')
            logits[0,idx].backward()
            a=saved.get('activation')
            g=saved.get('grad')
            if a is None or g is None:
                raise RuntimeError('没有收到Grad-CAM激活或梯度')
            weighted=(a.float()*g.float().mean(dim=(2,3),keepdim=True)).sum(1,keepdim=True)
            heat=_cam_F.relu(weighted)
            heat=_cam_F.interpolate(heat,size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0]
            heat=heat.detach().cpu().numpy()
            heat=(heat-heat.min())/(heat.max()-heat.min()+1e-8)
            img=norm_img.detach().float().cpu().numpy().transpose(1,2,0)
            img=np.clip(img*np.asarray(std).reshape(1,1,3)+np.asarray(mean).reshape(1,1,3),0,1)
            overlay=0.55*img+0.45*_cam_cm.get_cmap('jet')(heat)[...,:3]
            return img,heat,np.clip(overlay,0,1),pred,idx
    finally:
        h.remove()
        model.zero_grad(set_to_none=True)

def _cam_save_figure(image,heat,overlay,dest,title):
    fig,axes=plt.subplots(1,3,figsize=(11,3.8))
    axes[0].imshow(image);axes[0].set_title('Input')
    axes[1].imshow(heat,cmap='jet',vmin=0,vmax=1);axes[1].set_title('Grad-CAM')
    axes[2].imshow(overlay);axes[2].set_title('Overlay')
    for ax in axes: ax.axis('off')
    fig.suptitle(title,fontsize=10)
    fig.tight_layout()
    fig.savefig(dest,dpi=220,bbox_inches='tight')
    plt.close(fig)

def _cam_pick_by_individual(frame, count, seed, part, split='all'):
    """Return global row positions; use local RNG, with identical picks across models."""
    import hashlib
    if isinstance(count,bool) or not isinstance(count,(int,np.integer)) or count<0:
        raise ValueError('每个个体的CAM数量必须是非负整数')
    if split not in ('all','train','test'): raise ValueError('CAM split必须为all/train/test')
    if count==0: return []
    table=frame.copy()
    table['_cam_position']=np.arange(len(table),dtype=np.int64)
    if split!='all': table=table[table['experiment_split'].astype(str).eq(split)]
    result=[]
    for subject,group in table.groupby('subject_id',sort=True):
        subject=str(subject)
        order=['chunk_id','_cam_position'] if 'chunk_id' in group else ['_cam_position']
        candidates=group.sort_values(order)['_cam_position'].to_numpy(dtype=np.int64)
        salt=f'{int(seed)}|{part}|{subject}'.encode('utf-8')
        local_seed=int.from_bytes(hashlib.sha256(salt).digest()[:8],'little')
        rng=np.random.default_rng(local_seed)
        chosen=rng.choice(candidates,size=min(int(count),len(candidates)),replace=False)
        result.append((subject,sorted(int(i) for i in chosen)))
    return result

def _cam_subject_filename(subject):
    import hashlib,re
    subject=str(subject)
    label=re.sub(r'[^\w.-]+','_',subject,flags=re.UNICODE).strip('._')[:70] or 'individual'
    return label+'_'+hashlib.sha256(subject.encode('utf-8')).hexdigest()[:10]

def save_main_cam(model, model_name, folder, size, mean, std):
    if not ENABLE_CAM or CAM_IMAGES_PER_INDIVIDUAL==0: return
    try:
        _cam_target_layer(model,model_name)
    except NotImplementedError as error:
        print('CAM已跳过：',error);return
    selections=_cam_pick_by_individual(manifest,CAM_IMAGES_PER_INDIVIDUAL,CAM_RANDOM_SEED,CFG['part'],CAM_SPLIT)
    if not selections:
        print('CAM已跳过：所选范围没有个体/图块');return
    out=Path(folder)/('CAM_'+CAM_SPLIT)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for subject,indices in tqdm(selections,desc=model_name+' 每个个体CAM',leave=False):
        dataset=ExperimentDataset(indices,size,mean,std,train=False)
        subject_file=_cam_subject_filename(subject)
        for serial,position in enumerate(indices,start=1):
            image,truth=dataset[serial-1]
            img,heat,overlay,pred,target=_cam_single(model,model_name,image,mean,std,int(truth),CAM_TARGET)
            item=manifest.iloc[position]
            path=out/f'{subject_file}_CAM_{serial:03d}.png'
            _cam_save_figure(img,heat,overlay,path,
                            f'{subject} | {model_name} | target={CLASSES[target]} | predicted={CLASSES[pred]}')
            rows.append({'species':str(item['species']),'target':CLASSES[target],
                         'prediction':CLASSES[pred],'file':str(path),'split':str(item['experiment_split']),
                         'subject_id':subject,'image_id':str(item.get('image_id','')),
                         'chunk_id':str(item.get('chunk_id','')),'manifest_row':position,
                         'part':CFG['part'],'selection_scope':CAM_SPLIT,'random_seed':CAM_RANDOM_SEED})
    pd.DataFrame(rows).to_csv(out/'CAM清单.csv',index=False,encoding='utf-8-sig')
    print(f'{model_name}：{len(selections)}个个体，每个随机最多{CAM_IMAGES_PER_INDIVIDUAL}张1024图块，'
          f'共保存{len(rows)}张CAM：{out}')



def train_one_model(key):
    folder=RESULT_DIR/key; folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'best_model.pt'; complete=folder/'train_finished.json'
    model=None; feats=None; prob=None; ckpt=None
    try:
        seed_everything(CFG['seed'])
        print(f'\n========== {key}: 1024 全量微调 ==========',flush=True)
        use_saved=(MODE=='evaluate' or (REUSE_BEST and complete.exists() and checkpoint.exists()))
        resume=(folder/'last_checkpoint.pt').exists()
        model,feature_fn,size,batch,mean,std,dim=prepare_model(key,pretrained=not(use_saved or resume))
        settings=configure_model_runtime(key)
        batch=settings['batch_size']
        if use_saved:
            ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
            check_resume(ckpt,key,mean,std,allow_legacy=True)
            if MODE=='train':
                done=json.loads(complete.read_text())
                if done.get('data_signature')!=DATA_SIGNATURE or done.get('patch_version',PATCH_VERSION)!=PATCH_VERSION:
                    raise ValueError('训练完成标记不匹配')
            model.load_state_dict(ckpt['state_dict'],strict=True)
            print('训练已完成，复用最佳权重',flush=True)
        else:
            if MODE!='train': raise RuntimeError('没有可以评估的权重')
            history=run_train(key,model,size,batch,mean,std,folder,checkpoint)
            # The checkpoint is authoritative; plotting failure cannot invalidate finished training.
            atomic_json(dict(data_signature=DATA_SIGNATURE,patch_version=PATCH_VERSION,
                             last_epoch=int(history.epoch.max()),completed=True),complete)
            try: plot_train_history(history,folder/'训练曲线.png',key)
            except Exception: (folder/'PLOT_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
            ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
            model.load_state_dict(ckpt['state_dict'],strict=True)
        model.eval()
        if ENABLE_CAM and CAM_IMAGES_PER_INDIVIDUAL>0:
            try: save_main_cam(model,key,folder,size,mean,std)
            except Exception: (folder/'CAM_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        feats,prob=export_all_features(model,feature_fn,key,size,batch,mean,std,folder)
        metrics=save_test_reports(folder,prob)
        metrics.update(model=key,architecture=MODEL_REGISTRY[key][0],feature_dim=int(feats.shape[1]),
                       input_size=1024,batch_size=batch,
                       trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       best_epoch=ckpt['best_epoch'],best_epoch_test_macro_f1=ckpt['test_macro_f1'],pretrained=True)
        atomic_json(metrics,folder/'最佳模型与评估.json')
        (folder/'ERROR.txt').unlink(missing_ok=True)
        return metrics
    finally:
        for a in (feats,prob):
            if a is not None and hasattr(a,'_mmap'): a._mmap.close()
        # Scope exit releases optimizer, checkpoint dictionaries, hooks and model together.
        del feats,prob,ckpt,model

def run_all_models():
    metrics=[]; statuses=[]
    for key in MODEL_NAMES:
        try:
            metrics.append(train_one_model(key))
            statuses.append(dict(model=key,status='success',error=''))
        except Exception as error:
            message=f'{type(error).__name__}: {error}'
            (RESULT_DIR/key/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
            statuses.append(dict(model=key,status='failed',error=message))
            print(f'{key}失败，保留断点并继续其他模型：{message}',flush=True)
        # Outside except: traceback has been released before GPU cache cleanup.
        gc.collect()
        if DEVICE.type=='cuda': torch.cuda.empty_cache()
        pd.DataFrame(statuses).to_csv(RESULT_DIR/'模型运行状态.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(metrics).to_csv(RESULT_DIR/'模型测试指标总表.csv',index=False,encoding='utf-8-sig')
    failed=[s['model'] for s in statuses if s['status']!='success']
    if failed:
        print('注意：以下模型尚未完成，查看各自ERROR.txt，修复后重跑会自动续训：'+', '.join(failed),flush=True)
    else:
        print('全部11个模型训练、评估与特征导出完成。',flush=True)
    return metrics,statuses
