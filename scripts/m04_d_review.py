"""Record explicit local human review. No model fitting or automatic label approval."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--record',type=Path,required=True,help='consented sample record.json')
    p.add_argument('--reviewer',required=True,help='pseudonymous reviewer ID')
    p.add_argument('--decision',choices=['approved','rejected'],required=True)
    p.add_argument('--label',choices=['signature','partial_signature','handwriting','no_signature'],required=True)
    args=p.parse_args()
    record=json.loads(args.record.read_text())
    if record.get('policy')!='m04-d-v1' or record.get('consent') is not True:
        raise ValueError('current consent is required')
    record.update(review_status=args.decision,label=args.label,reviewer=args.reviewer,reviewed_at=datetime.now(timezone.utc).isoformat())
    args.record.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__': main()
