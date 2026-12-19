"""Keep transitive writer/source/pixel groups together, respecting frozen splits."""
import hashlib


def grouped_split(records):
    parent=list(range(len(records)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,r in enumerate(records):
        for key in ('writer_id','source_id','sha256','pixel_sha256'):
            value=r.get(key)
            if not value: continue
            identity=(key,value)
            if identity in seen: parent[root(i)]=root(seen[identity])
            else: seen[identity]=i
    groups={}
    for i,r in enumerate(records): groups.setdefault(root(i),[]).append(r)
    result=[]
    for group in groups.values():
        frozen={r['split'] for r in group if r.get('split') in ('train','validation','test')}
        if len(frozen)>1:
            split='quarantine'
        elif frozen:
            split=next(iter(frozen))
        else:
            key=min(r['writer_id'] for r in group)
            bucket=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%10
            split='train' if bucket<7 else 'validation' if bucket<9 else 'test'
        for r in group: result.append(dict(r,assigned_split=split))
    return result
