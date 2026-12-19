"""Fetch one source archive from Mendeley's official public Download All ZIP using HTTP ranges."""
from pathlib import Path
import hashlib
import io
import struct
import zipfile
import zlib
import requests

ROOT=Path(__file__).resolve().parents[1]
SHA='8a62f95bd80a90399ddd7d23e3d63f665c69db1afe0c37dfd52a55ea537ddde6'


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
    path=ROOT/'data/m04_a/1-100.rar';path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        # Normal official Download All endpoint issues a public short-lived storage URL.
        response=requests.get('https://data.mendeley.com/public-api/zip/ghvhwcpkbg/download/1',stream=True,timeout=30)
        response.raise_for_status();url=response.url;size=int(response.headers['Content-Length']);response.close()
        remote=RemoteZip(url,size)
        with zipfile.ZipFile(remote) as archive:
            info=next(i for i in archive.infolist() if i.filename.endswith('/1-100.rar') or i.filename=='1-100.rar')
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
            if hashlib.sha256(temp.read_bytes()).hexdigest()!=SHA:raise ValueError('dataset archive checksum mismatch')
            temp.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('dataset archive checksum mismatch')
    print('CC BY 4.0 원본 데이터 다운로드·해시 검증 완료',flush=True)


if __name__=='__main__':main()
