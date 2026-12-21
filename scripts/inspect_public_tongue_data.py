"""Download the explicitly public TongueBench release into research quarantine.

Never modifies training manifests, business records, labels, or weights.
"""
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import urllib.request
import zipfile
from datetime import datetime, timezone
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/public_dataset_intake_20261030'
OUT.mkdir(parents=True, exist_ok=True)
DB = ROOT / 'local_data/research_datasets.sqlite'
DB.parent.mkdir(parents=True, exist_ok=True)

def fetch(url):
    return urllib.request.urlopen(url, timeout=60)

def main():
    with fetch('https://zenodo.org/api/records/20701289') as response:
        metadata = json.load(response)
    (OUT / 'tonguebench_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    assert metadata['metadata']['access_right'] == 'open'
    assert metadata['metadata']['license']['id'] == 'cc-by-4.0'
    file = metadata['files'][0]
    archive = OUT / 'TongueBench Dataset.zip'
    if not archive.exists():
        partial = archive.with_suffix('.download')
        with fetch(file['links']['self']) as response, partial.open('wb') as target:
            size = 0
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
                size += len(chunk)
                if size % (50 * 1024 * 1024) < 1024 * 1024:
                    print(f'Downloaded {size // 1048576} MiB', flush=True)
        assert size == file['size'], (size, file['size'])
        partial.rename(archive)
    md5 = hashlib.md5()
    with archive.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            md5.update(chunk)
    assert 'md5:' + md5.hexdigest() == file['checksum'], 'Archive checksum mismatch'
    known = {}
    for task in ('classification', 'detection', 'segmentation'):
        data = json.loads((ROOT / f'outputs/training_data_v3/{task}.json').read_text(encoding='utf-8'))
        for partition, records in data['partitions'].items():
            for record in records:
                for key in ('sha256', 'pixel_sha256'):
                    if record.get(key):
                        known.setdefault(record[key], set()).add(f'{task}:{partition}')
    conn = sqlite3.connect(DB)
    conn.executescript('''
      CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY,url TEXT,license TEXT,status TEXT,metadata_path TEXT,checked_at TEXT);
      CREATE TABLE IF NOT EXISTS samples(source_id TEXT,archive_member TEXT,sha256 TEXT,pixel_sha256 TEXT,width INTEGER,height INTEGER,duplicate_of TEXT,status TEXT,reason TEXT,PRIMARY KEY(source_id,archive_member));
    ''')
    conn.execute('INSERT OR REPLACE INTO sources VALUES(?,?,?,?,?,?)', ('tonguebench','https://zenodo.org/records/20701289','CC-BY-4.0','quarantine',str(OUT/'tonguebench_metadata.json'),datetime.now(timezone.utc).isoformat()))
    entries, errors, duplicates, seen = [], [], [], {}
    with zipfile.ZipFile(archive) as package:
        inventory = [{'name': x.filename, 'size': x.file_size} for x in package.infolist() if not x.is_dir()]
        (OUT/'archive_inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
        labels = [x for x in inventory if Path(x['name']).suffix.lower() in ('.xlsx','.csv','.json','.txt','.xml','.xls')]
        for item in inventory:
            name = item['name']
            if Path(name).suffix.lower() not in ('.jpg','.jpeg','.png','.bmp','.webp'):
                continue
            try:
                raw = package.read(name)
                sha = hashlib.sha256(raw).hexdigest()
                with Image.open(io.BytesIO(raw)) as original:
                    rgb = ImageOps.exif_transpose(original).convert('RGB')
                    pixel = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    width, height = rgb.size
                dup = sorted(known.get(sha, set()) | known.get(pixel, set()))
                if sha in seen:
                    dup.append('external:' + seen[sha])
                seen[sha] = name
                reason = 'pending_label_mapping;subject_independence_unknown;near_duplicate_review_pending'
                if dup:
                    duplicates.append({'name': name,'matches':dup})
                    reason += ';exact_duplicate'
                conn.execute('INSERT OR REPLACE INTO samples VALUES(?,?,?,?,?,?,?,?,?)', ('tonguebench',name,sha,pixel,width,height,json.dumps(dup),'quarantine',reason))
                entries.append(name)
            except Exception as exc:
                errors.append({'name':name,'error':str(exc)})
    conn.commit()
    assert conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    summary = {'source':'TongueBench','archive_checksum_verified':True,'archive_files':len(inventory),'readable_images':len(entries),'image_errors':errors,'annotation_candidates':labels,'exact_duplicates':duplicates,'training_accepted':0,'database':str(DB),'limitations':['No semantic labels assigned','Image-level labels do not provide lesion boxes','Byte and RGB pixel deduplication only; transformed duplicates and patient identity remain unverified','No test inference performed; only existing manifest hashes read']}
    (OUT/'intake_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    conn.close()

if __name__ == '__main__':
    main()
