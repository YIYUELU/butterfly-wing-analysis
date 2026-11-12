# Part of the shared butterfly pipeline; launched by main.py.

all_metrics,model_status=run_all_models()

if all_metrics:
    ms=pd.DataFrame(all_metrics).sort_values('test_macro_f1',ascending=False)
    print('\nTest指标（训练期间用同一Test选最佳Epoch）：')
    display(ms[['model','test_accuracy','test_macro_f1','test_weighted_f1','best_epoch']])
    fig,ax=plt.subplots(figsize=(max(10,len(ms)*1.2),5))
    x=np.arange(len(ms));ax.bar(x-.18,ms.test_accuracy,width=.36,label='Accuracy')
    ax.bar(x+.18,ms.test_macro_f1,width=.36,label='Macro F1')
    ax.set_xticks(x,ms.model,rotation=35,ha='right');ax.set_ylim(0,1.03)
    ax.set_title('Trained backbones — independent test comparison');ax.legend();fig.tight_layout()
    fig.savefig(RESULT_DIR/'多模型测试指标对照.png',dpi=160);plt.close(fig)
else:raise RuntimeError('没有成功训练/加载的模型，查看模型运行状态.csv')
