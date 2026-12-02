"""Check the real release gates and build a saved live snapshot without API credentials."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "traffic_system"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT / "traffic_system")
    # Never start collection during installation checks.
    os.environ["ANTROUTE_COLLECT"] = "0"
    from app.study_policy import live_status, study_status
    from app.main import get_live_network, get_network
    if not args.live_only:
        print("Checking historical release (including the 16 GB table checksum)...", flush=True)
        historical = study_status()
        if not historical["ready"]:
            raise RuntimeError(historical["message"])
        network = get_network()
        print(f"Historical release ready: {len(network.roads):,} roads", flush=True)
    print("Checking saved live data (first road matching can take a minute)...", flush=True)
    live = live_status()
    if not live["ready"]:
        raise RuntimeError(live["message"])
    network = get_live_network()
    print(f"Live release ready: {len(network.roads):,} roads; {live['captures']:,} saved captures; "
          f"latest usable {live['latest_capture']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Installation check failed: {error}", file=sys.stderr)
        sys.exit(1)
