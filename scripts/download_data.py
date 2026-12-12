"""공식 TrashNet ZIP 다운로드, checksum 확인 및 안전한 압축 해제."""
import hashlib,json,sys,urllib.request,zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def main():
    data = ROOT / 'data'; source = json.loads((data / 'source.json').read_text())
    archive = data / 'trashnet.zip'
    if not archive.exists():
        print('공식 데이터 다운로드 중 (약 43 MB)...')
        temporary = archive.with_suffix('.download')
        try:
            with urllib.request.urlopen(source['url'], timeout=120) as response, temporary.open('wb') as dst:
                while chunk := response.read(1024 * 1024):
                    dst.write(chunk)
            temporary.replace(archive)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != source['archive_sha256']:
        raise ValueError('원본 ZIP checksum 불일치. 파일을 확인한 뒤 data/trashnet.zip을 삭제하고 다시 받으세요.')
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = (data / name).resolve()
            if name.startswith('dataset-resized/') and target.is_relative_to(data.resolve()):
                z.extract(name, data)
    split = json.loads((data / 'split.json').read_text())
    for row in split['rows']:
        if not (data / 'dataset-resized' / row['path']).is_file():
            raise FileNotFoundError(row['path'])
    print('준비 완료:', len(split['rows']), '장 (중복·레이블 충돌 제외 후 고정 분할)')

if __name__ == '__main__':
    main()
