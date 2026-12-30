from content import *
def typed(x):
 try:return int(x)
 except:
  try:return float(x)
  except:return x or None
def convert(a):
 return [list(a[0])]+[[typed(v) for v in x.values()] for x in a]
x=convert(list(csv.DictReader(open('FINAL_RESULTS.csv',encoding='utf-8-sig')))+data('fixed_extra'))
x[0]='任务 源策略 工况或次数 源成功数 目标成功数 源成功率 目标成功率 PRR 变化(百分点) 原成功保留 原生 适配 双成功 丢失 新增 双失败 源95%(%) 目标95%(%) PRR区间(%) 差值区间(百分点) McNemar_p'.split()
x[4][0]='固定重复（1种布局）';x[5][0]='固定扰动'
out={'迁移结果':x}
for a,b in zip(['groups','pairs','lost','train','stages','replay','ablation','recovery'],['对照组','工况配对','迁移丢失','同预算训练','操作环节','开环重放','摩擦消融','适配前后']):out[b]=convert(data(a))
P('reports/tables.json').write_text(json.dumps(out,ensure_ascii=False))
