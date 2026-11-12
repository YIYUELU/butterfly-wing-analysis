"""Command-line entry point for the butterfly image pipeline."""
import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
STAGES = HERE / 'pipeline'
OUTPUT_KEYS = {
    'cam': 'cam', 'species-tree': 'species_tree', 'family-tree': 'family_tree',
    'consensus-tree': 'consensus_tree', 'species-umap': 'species_umap',
    'chunk-umap': 'chunk_umap', 'heatmap': 'heatmap', 'unseen-cam': 'unseen_cam',
    'unseen-tree': 'unseen_tree', 'unseen-umap': 'unseen_umap',
    'unseen-predictions': 'unseen_predictions', 'unseen-features': 'unseen_save_features',
}

def parse_args(argv=None):
    parser=argparse.ArgumentParser(description='Train and analyze butterfly wing images.')
    parser.add_argument('--workspace',default='/root/autodl-tmp',help='Data and model workspace.')
    parser.add_argument('--data-path',help='Root directory containing species/individual/image files.')
    parser.add_argument('--output-root',help='Parent directory for model results.')
    parser.add_argument('--experiment',help='Experiment name; keep it unchanged to resume.')
    parser.add_argument('--parts',choices=['front','rear','both'],default='both')
    parser.add_argument('--models',help='Comma-separated model names; default: all 11.')
    parser.add_argument('--mode',choices=['all','train','analysis','unseen'],default='all')
    parser.add_argument('--outputs',help='Comma-separated output types; omit to retain notebook defaults.')
    parser.add_argument('--cam-count',type=int,help='Number of random chunks per individual for CAM.')
    parser.add_argument('--unseen-samples',help='JSON file describing unseen individuals.')
    parser.add_argument('--unseen-model',default='ResNet50',help='Model used for unseen inference.')
    parser.add_argument('--download-weights',action='store_true',help='Download missing pretrained weights before running.')
    parser.add_argument('--download-only',action='store_true',help='Download selected pretrained weights and exit.')
    return parser.parse_args(argv)

def run_stage(name,state):
    path=STAGES/name
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),state)

def main(argv=None):
    args=parse_args(argv)
    if args.cam_count is not None and args.cam_count<0:raise ValueError('--cam-count must be non-negative')
    state={'__name__':'butterfly_pipeline','PIPELINE_WORKSPACE':args.workspace,
           'PIPELINE_UNSEEN_MODEL':args.unseen_model,'PIPELINE_UNSEEN_SAMPLES':{}}
    run_stage('settings.py',state)
    if args.data_path:state['DATA_PATH']=str(Path(args.data_path).expanduser())
    if args.output_root:state['OUTPUT_ROOT']=str(Path(args.output_root).expanduser())
    if args.experiment:state['EXPERIMENT_NAME']=args.experiment
    if args.models:
        selected=[s.strip() for s in args.models.split(',') if s.strip()]
        if not selected or len(selected)!=len(set(selected)):raise ValueError('--models must contain unique model names')
        missing=set(selected)-set(state['MODEL_REGISTRY'])
        if missing:raise ValueError('Unknown model names: '+', '.join(sorted(missing)))
        state['MODEL_NAMES']=selected
    if args.outputs is not None:
        requested={x.strip() for x in args.outputs.split(',') if x.strip()}
        unknown=requested-set(OUTPUT_KEYS)
        if unknown:raise ValueError('Unknown output types: '+', '.join(sorted(unknown)))
        for name,key in OUTPUT_KEYS.items():state['OUTPUT_SWITCHES'][key]=name in requested
    if args.cam_count is not None:state['OUTPUT_SWITCHES']['cam_count_per_individual']=args.cam_count
    state.update(ENABLE_CAM=state['OUTPUT_SWITCHES']['cam'],
                 CAM_IMAGES_PER_INDIVIDUAL=state['OUTPUT_SWITCHES']['cam_count_per_individual'],
                 ENABLE_SPECIES_TREE=state['OUTPUT_SWITCHES']['species_tree'],
                 ENABLE_FAMILY_TREE=state['OUTPUT_SWITCHES']['family_tree'],
                 ENABLE_CONSENSUS_TREE=state['OUTPUT_SWITCHES']['consensus_tree'],
                 ENABLE_SPECIES_UMAP=state['OUTPUT_SWITCHES']['species_umap'],
                 ENABLE_CHUNK_UMAP=state['OUTPUT_SWITCHES']['chunk_umap'],
                 ENABLE_UMAP=state['OUTPUT_SWITCHES']['species_umap'] or state['OUTPUT_SWITCHES']['chunk_umap'],
                 ENABLE_HEATMAP=state['OUTPUT_SWITCHES']['heatmap'])
    if args.unseen_samples:
        with open(args.unseen_samples,encoding='utf-8') as f:state['PIPELINE_UNSEEN_SAMPLES']=json.load(f)
        if not isinstance(state['PIPELINE_UNSEEN_SAMPLES'],dict) or not state['PIPELINE_UNSEEN_SAMPLES']:
            raise ValueError('--unseen-samples must be a nonempty JSON object')
    if args.mode=='unseen' and not args.unseen_samples:raise ValueError('--mode unseen requires --unseen-samples')
    if args.unseen_model not in state['MODEL_REGISTRY']:raise ValueError('Unknown --unseen-model')
    run_stage('weights.py',state)
    if args.download_weights or args.download_only:
        state['DOWNLOAD_MODEL_NAMES']=list(state['MODEL_NAMES'])
        run_stage('download_weights.py',state)
    if args.download_only:return
    for stage in ('fonts.py','data.py','aggregation.py','models.py','training.py'):run_stage(stage,state)
    parts={'front':['前翅中室'],'rear':['后翅中室'],'both':['前翅中室','后翅中室']}[args.parts]
    original_cfg=copy.deepcopy(state['CFG'])
    failures=[]
    for part in parts:
        state['CFG']=copy.deepcopy(original_cfg);state['CFG']['part']=part
        state['RUN_DIR']=Path(state['WORK_ROOT'])/(part+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8])
        state['RUN_DIR'].mkdir(parents=True,exist_ok=False)
        state['RESULT_DIR']=Path(state['OUTPUT_ROOT'])/part/state['EXPERIMENT_NAME']
        state['RESULT_DIR'].mkdir(parents=True,exist_ok=True)
        print(f'\n[{part}] {state["RESULT_DIR"]}',flush=True)
        try:
            if args.mode!='unseen':
                run_stage('prepare_data.py',state)
                if args.mode in ('all','train'):run_stage('train_run.py',state)
                if args.mode in ('all','analysis'):
                    run_stage('visualization.py',state);run_stage('analysis_run.py',state)
            if args.unseen_samples and args.mode in ('all','analysis','unseen'):run_stage('unseen.py',state)
            if args.mode in ('all','train'):
                failures.extend(part+': '+s['model'] for s in state.get('model_status',[]) if s['status']!='success')
            if args.mode in ('all','analysis'):
                failures.extend(part+': '+s['model']+' (analysis)' for s in state.get('feature_status',[]) if s['status']!='ok')
        except Exception as error:
            failures.append(part+': '+str(error))
            import traceback
            traceback.print_exc()
        pixels=state.pop('PIXELS',None)
        if pixels is not None and hasattr(pixels,'_mmap'):pixels._mmap.close()
    if failures:raise SystemExit('Incomplete runs:\n'+'\n'.join(failures))
    print('All requested work completed.')

if __name__=='__main__':main()
