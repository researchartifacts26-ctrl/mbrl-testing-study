"""Report availability of the compact FrozenLake CSV analysis inputs."""

import argparse
import json
from pathlib import Path


def availability(results_dir):
    results_dir = Path(results_dir)
    contract = json.loads(Path(__file__).with_name("analysis_contract.json").read_text())
    folder = results_dir / contract["csv_analysis_input_folder"]
    required = contract["csv_analysis_inputs"]
    present = [name for name in required if (folder / name).is_file()]
    missing = [name for name in required if name not in present]
    native = all((results_dir / "muprl_final_stage" / name).is_file()
                 for name in ("blocks.csv", "selections.csv", "population_outcomes.csv", "settings.json", "provenance.json"))
    ready = not missing and native
    return {
        "configuration": contract["configuration"],
        "status": "saved_csv_analysis_available_with_final_ci_alignment_limit" if ready else "missing_compact_analysis_inputs",
        "analysis_ready": ready,
        "final_pdf_exact_reproduction_complete": False,
        "verification": "csv_adapter.py recalculates and checks original saved summaries and statistical tests",
        "available_analysis_csv_files": present,
        "missing_analysis_csv_files": missing,
        "saved_native_stage_available": native,
        "final_alignment_gaps": contract["final_alignment_gaps"],
        "normalized_streams_required_for_csv_analysis": False,
        "missing_values_replaced_with_zeros": False
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(availability(args.results_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
