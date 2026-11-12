# Part of the shared butterfly pipeline; launched by main.py.

DOWNLOAD_STATUS={}
for name in DOWNLOAD_MODEL_NAMES:
    print(f'\n[{name}] 下载源：{PRETRAINED_SPECS[name]["hub"]}',flush=True)
    status,msg=download_one_pretrained(name)
    DOWNLOAD_STATUS[name]={'status':status,'info':msg,'path':str(PRETRAINED_PATHS[name])}
    print('  结果：',status,msg if status!='FAILED' else msg[:250])

log_file=PRETRAINED_ROOT/'download_status.json'
log_file.write_text(json.dumps(DOWNLOAD_STATUS,ensure_ascii=False,indent=2),encoding='utf-8')

ok=[k for k in DOWNLOAD_MODEL_NAMES if check_downloaded_weight(k)]
failed=[k for k in DOWNLOAD_MODEL_NAMES if not check_downloaded_weight(k)]
print('\n========== 下载汇总 ==========')
print('本地可用:',len(ok),ok)
print('尚未下载:',len(failed),failed)
print('状态文件:',log_file)
if failed:
    print('如果国内两源均无法访问，请在自己的浏览器下载相应模型文件，上传到上面打印的固定目录。')
if failed and STOP_AFTER_DOWNLOAD_FAILURE:
    raise RuntimeError('未全部下载成功：'+', '.join(failed))
