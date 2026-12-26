from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from lunar_revision.campaign import run
from lunar_revision.io import read_json
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    args=parser.parse_args()
    result=run(read_json(args.config))
    print(json.dumps(result,indent=2,default=str))

