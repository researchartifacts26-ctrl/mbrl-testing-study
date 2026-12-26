"""CLI equivalent of the notebook's visible configuration/execution cells."""
import argparse
import json
from pets_revision.config import StudyConfig
from pets_revision.campaign import run,progress_snapshot
from pets_revision.subject import selected_inventory

parser=argparse.ArgumentParser()
parser.add_argument("--config",help="JSON file containing StudyConfig fields")
parser.add_argument("--mode",choices=["preflight","profile","validate_first","continue_campaign","analyze_only"])
parser.add_argument("--progress",action="store_true")
parser.add_argument("--inventory",action="store_true")
args=parser.parse_args()
values=json.load(open(args.config)) if args.config else {}
if args.mode:values["mode"]=args.mode
config=StudyConfig(**values).validate()
if args.progress:print(json.dumps(progress_snapshot(config),indent=2))
elif args.inventory:print(json.dumps(selected_inventory(config.source_dir),indent=2))
else:run(config)

