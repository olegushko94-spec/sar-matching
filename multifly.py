"""Read just the INS and radar records of published MultiFly scenes 3 and 4, 50 m."""
import hashlib
import io
import json
import struct
import subprocess
import zipfile
import zlib
from pathlib import Path

ROOT = 'https://huggingface.co/datasets/Fraunhofer-IVI-Ingolstadt/MultiFly/resolve/ec8caa9db09830157e9b9b9786800a9e54328590'
cfg = json.loads(Path('config.json').read_text())
SCENE, SIZE, RANGES = cfg['scene'],cfg['size'],cfg['ranges']
class Tail(io.BytesIO):
    """Translate offsets of the ZIP central directory back to original archive offsets."""
    def __init__(self, tail):
        super().__init__(tail)
        self.base = SIZE - len(tail)
    def tell(self):
        return super().tell() + self.base
    def seek(self, offset, whence=0):
        return super().seek(offset - self.base if whence == 0 else offset, whence) + self.base

def ensure():
    for name, digest in cfg['sha256'].items():
        target = Path(name)
        if not target.exists() and Path.cwd().name=='scene_3_prior':
            previous=Path('../scene_3')/name
            if previous.exists():
                import shutil
                shutil.copyfile(previous,target)
        if not target.exists():
            args = ['curl', '-fsSL', '--retry', '2', '--max-time', '160']
            if name in RANGES:
                start, end = RANGES[name]
                args += ['--max-filesize', str(end-start+1), '--range', f'{start}-{end}', ROOT+f'/scenes/scene_{SCENE}_50m.zip']
            else:
                args += [ROOT+'/calibration/'+name]
            tmp = Path(name+'.partial')
            subprocess.run(args+['-o',str(tmp)], check=True)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise IOError('Download checksum mismatch: '+name)
            tmp.replace(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise IOError('Checksum mismatch: '+name)

def opened():
    ensure()
    out = {}
    with zipfile.ZipFile(Tail(Path(f'{SCENE}_50.end').read_bytes())) as z:
        for folder in ['ins','radar']:
            name = f'{SCENE}_50.'+folder
            chunk = Path(name).read_bytes()
            for n in z.infolist():
                if '/'+folder+'/' not in n.filename or n.is_dir():
                    continue
                i = n.header_offset - RANGES[name][0]
                if chunk[i:i+4] != b'PK\x03\x04' or n.compress_type not in (0,8):
                    raise ValueError(n.filename)
                a,b = struct.unpack_from('<HH',chunk,i+26)
                start = i+30+a+b
                block = chunk[start:start+n.compress_size]
                raw = zlib.decompress(block,-15) if n.compress_type==8 else block
                if len(raw)!=n.file_size or zlib.crc32(raw)!=n.CRC:
                    raise IOError(n.filename)
                out[n.filename.split('m/')[1]]=raw
    return out
