from sigmatch.data.splits import grouped_split


def test_transitive_document_and_writer_group():
    rows=[dict(writer_id='a',source_id='page1'),dict(writer_id='b',source_id='page1'),dict(writer_id='b',source_id='page2')]
    result=grouped_split(rows)
    assert len({r['assigned_split'] for r in result})==1
    assert {r['writer_id']:r['assigned_split'] for r in result}=={r['writer_id']:r['assigned_split'] for r in grouped_split(rows[::-1])}


def test_frozen_pixel_conflict_quarantined():
    rows=[dict(writer_id='a',source_id='one',pixel_sha256='same',split='train'),dict(writer_id='b',source_id='two',pixel_sha256='same',split='test')]
    assert all(r['assigned_split']=='quarantine' for r in grouped_split(rows))
