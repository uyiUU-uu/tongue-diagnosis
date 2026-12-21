"""Record technical observations and next-version holds; never rewrite labels."""
import json,sqlite3,html,hashlib,re
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/crack_pair_quality_20261030'

def main():
 rows=json.loads((OUT/'technical_checks.json').read_text(encoding='utf-8'))
 notes={0:'清晰度低，局部细节难辨；原图已有此现象',6:'尺寸偏小且可见像素化',7:'原图及训练图均保留白色轮廓描边标记',14:'整体偏暗，建议复核可用性',18:'可见明显块状像素化',20:'清晰度低，需复核细节可辨性',21:'输入尺寸偏小',24:'输入尺寸偏小且可见像素化',27:'输入尺寸偏小且细节有限',36:'原图为局部近景；无法据此确认整体舌体完整性',39:'局部细节模糊，建议复核',40:'整体偏暗，建议复核可用性',43:'输入尺寸偏小',45:'原图及训练图均保留白色轮廓描边标记'}
 semantic={12,15,17,20,38,41,44}
 conn=sqlite3.connect(ROOT/'local_data/research_datasets.sqlite')
 conn.execute('''CREATE TABLE IF NOT EXISTS training_group_holds(audit_id TEXT,group_id TEXT,task TEXT,status TEXT,reason TEXT,PRIMARY KEY(audit_id,group_id,task))''')
 holds=[]
 for r in rows:
  i=r['index'];r['visual_technical_note']=notes.get(i,'总览未见明显技术异常；不代表医学标签通过')
  r['semantic_attention']=i in semantic
  if i in semantic:r['semantic_note']='来源标签normal，但可见线状/分叉纹理；需专业核对定义，不自动认定为裂纹或错标'
  if i in (7,45):status='hold_next_version_annotation_artifact';task='all';reason=notes[i]
  elif r['technical_flags'] or i in notes:status='pending_technical_review';task='all';reason=notes.get(i,'技术筛查提示')
  elif i in semantic:status='pending_semantic_review';task='crack';reason=r['semantic_note']
  else:continue
  if i in semantic:reason+='；语义同样待审'
  item={'group':r['group'],'task':task,'status':status,'reason':reason,'sample_index':i,'training_path':r['training_path']};holds.append(item)
  conn.execute('INSERT OR REPLACE INTO training_group_holds VALUES(?,?,?,?,?)',('crack_pair_quality_20261030',r['group'],task,status,reason))
 conn.commit();assert conn.execute('PRAGMA integrity_check').fetchone()[0]=='ok';conn.close()
 manifest=ROOT/'outputs/training_data_v3/classification.json';data=json.loads(manifest.read_text(encoding='utf-8'))
 hold_by_group={r['group']:r for r in holds}
 excluded=[]
 for split in ('train','val'):
  for r in data['partitions'][split]:
   if r['group'] in hold_by_group:excluded.append({'split':split,'path':r['path'],'group':r['group'],'hold':hold_by_group[r['group']]})
 (OUT/'review_observations.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'next_version_hold_groups.json').write_text(json.dumps(holds,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'next_version_hold_records.json').write_text(json.dumps(excluded,ensure_ascii=False,indent=2),encoding='utf-8')
 page=['<meta charset="utf-8"><h1>48组技术复核结果</h1><p>原标签保留。左侧为同名原图，右侧为训练输入；图片宽度为预览缩放。待审项不进入下一版验收通过清单，但本轮不改冻结清单。</p>']
 for r in rows:
  i=r['index'];page.append(f'<h3>#{i:02d} {r["split"]} / 来源裂纹标签={r["label"]}（0阳性，1正常）</h3>')
  for mode in ('original','training'):page.append(f'<img width="340" src="../crack_lineage_20261030/images/{i}_{mode}.jpg">')
  page.append('<p>'+html.escape(r['visual_technical_note'])+'</p>')
  if r['semantic_attention']:page.append('<p>'+html.escape(r['semantic_note'])+'</p>')
  page.append('<p>训练尺寸='+str(r['training_size'])+f'；原图裁剪匹配相关性={r["direct_crop_correlation"]:.4f}</p>')
 (OUT/'index.html').write_text(''.join(page),encoding='utf-8')
 summary={'pairs':48,'automated_flags':sum(bool(r['technical_flags']) for r in rows),'visible_annotation_artifacts':2,'semantic_attention_examples':len(semantic),'next_version_hold_groups':len(holds),'associated_train_val_records':len(excluded),'hold_status_counts':dict(Counter(r['status'] for r in holds)),'minimum_crop_correlation':min(r['direct_crop_correlation'] for r in rows),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'original_files_deleted':0,'labels_changed':0}
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 report=f'''# 48组裂纹样本技术复核

已完成48组原图/训练输入的自动技术检查与4张总览的逐项目视检查。原标签与文件保留，未删除、未重训、未触碰冻结test。

明确结果：原图裁剪匹配的最低相关性{summary['minimum_crop_correlation']:.4f}，未见明显配错图证据。匹配仅检验几何/灰度相似，不能确认标签正确或舌缘完整。

自动筛查8组：6组训练输入短边小于256像素，2组300像素归一化后的Laplacian方差低于30。阈值是复核提示，不等于确认图不可用；缩放无法补回原始细节。

目视发现#7与#45保留明显白色描边线，原图也已有该标记，不能归因于本项目裁剪程序。已登记为下一版暂缓使用项，建议优先寻找无标记原图；不能用AI去线后声称恢复真实图。其他偏暗、模糊、像素化及局部近景分别登记待审，不能仅凭总览认证全图技术合格。

7组normal标签图中可见线状/分叉纹理，作为语义优先复核示例；不自动判定为裂纹或错标，不自动反转标签。具体索引与原图见index.html。标注依据仍需具备相关知识的人员确认。

共登记{len(holds)}个下一版暂缓源图组，关联当前train/val的{len(excluded)}条分类记录；按源组纳入同源衍生图，避免只暂缓一张而留下增强副本。完整清单见next_version_hold_groups.json和next_version_hold_records.json。语义问题按crack任务记录，图像质量问题按all任务记录，均为复核门槛，不改变既有多任务标签。

待审记录已写入独立研究库training_group_holds。本次仅形成下一版准入约束清单，没有改写正在使用的冻结清单，也没有宣布其余样本已完成医学验收。后续生成任何实验清单时应显式应用这些约束，并保留清单版本与排除理由。

下一步优先寻找#7/#45的无描边来源，并对7组语义示例核对原始标注标准；缺乏复核人员时继续保持pending。现阶段不以增加轮次或自动重标替代这些工作。
'''
 (OUT/'REPORT.md').write_text(report,encoding='utf-8')
 for link in re.findall(r'src="([^"]+)"',''.join(page)):assert (OUT/link).is_file()
 assert summary['manifest_sha256']==json.loads((ROOT/'outputs/crack_lineage_20261030/summary.json').read_text(encoding='utf-8'))['manifest_sha256']
 print(json.dumps(summary,ensure_ascii=True))

if __name__=='__main__':main()
