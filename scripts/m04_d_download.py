"""Fetch one source archive from Mendeley's official public Download All ZIP using HTTP ranges."""
from pathlib import Path
import hashlib
import io
import struct
import zipfile
import zlib
import requests

ROOT=Path(__file__).resolve().parents[1]
SHA='8d2b453d4a9789b172cf4c54ee0f083a3ec4ec0fbcdca61aed229f138a3f0628' # locally pinned first-download digest; not publisher checksum


class RemoteZip(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.offset=0
    def seekable(self):return True
    def tell(self):return self.offset
    def seek(self,offset,whence=0):
        self.offset=offset if whence==0 else self.offset+offset if whence==1 else self.size+offset
        return self.offset
    def read(self,n=-1):
        n=self.size-self.offset if n<0 else min(n,self.size-self.offset)
        if n<=0:return b''
        r=requests.get(self.url,headers={'Range':f'bytes={self.offset}-{self.offset+n-1}'},timeout=60)
        r.raise_for_status()
        if r.status_code!=206:raise ValueError('range request not supported')
        self.offset+=len(r.content);return r.content


def main():
    path=ROOT/'data/m04_d/401-420.rar';path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        # Normal official Download All endpoint issues a public short-lived storage URL.
        response=requests.get('https://data.mendeley.com/public-api/zip/ghvhwcpkbg/download/1',stream=True,timeout=30)
        response.raise_for_status();url=response.url;size=int(response.headers['Content-Length']);response.close()
        remote=RemoteZip(url,size)
        with zipfile.ZipFile(remote) as archive:
            info=next(i for i in archive.infolist() if i.filename.endswith('/401-420.rar') or i.filename=='401-420.rar')
            remote.seek(info.header_offset);header=remote.read(30)
            name_length,extra_length=struct.unpack_from('<HH',header,26)
            start=info.header_offset+30+name_length+extra_length
            r=requests.get(url,headers={'Range':f'bytes={start}-{start+info.compress_size-1}'},stream=True,timeout=60)
            r.raise_for_status()
            if r.status_code!=206:raise ValueError('range request not supported')
            decompressor=zlib.decompressobj(-15) if info.compress_type==zipfile.ZIP_DEFLATED else None
            if info.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):raise ValueError('unsupported zip compression')
            temp=path.with_suffix('.partial')
            with temp.open('wb') as output:
                for chunk in r.iter_content(1024*1024):output.write(decompressor.decompress(chunk) if decompressor else chunk)
                if decompressor:output.write(decompressor.flush())
            if SHA and hashlib.sha256(temp.read_bytes()).hexdigest()!=SHA:raise ValueError('dataset archive checksum mismatch')
            temp.rename(path)
    if SHA and hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('dataset archive checksum mismatch')
    print('Downloaded; pinned local SHA-256 (no publisher checksum):',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':main()
