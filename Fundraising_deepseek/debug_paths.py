# Create a quick debug script
# src/visualization/debug_files.py
from pathlib import Path
import json

def check_specific_files():
    print("🔍 Checking for pipeline output files...")
    
    required_files = [
        "current_topics.json",
        "topic_scores.json", 
        "donor_affinities.json",
        "geo_channel_targets.json"
    ]
    
    root_path = Path(".")
    
    print(f"Looking in: {root_path.absolute()}")
    print("\n📁 All JSON files found:")
    json_files = list(root_path.glob("*.json"))
    for file in json_files:
        print(f"   {file.name}")
    
    print("\n✅ Missing pipeline files:")
    missing = []
    for file in required_files:
        if (root_path / file).exists():
            print(f"   ✅ FOUND: {file}")
            try:
                data = json.loads((root_path / file).read_text())
                print(f"      Keys: {list(data.keys()) if isinstance(data, dict) else 'List length: ' + str(len(data))}")
            except Exception as e:
                print(f"      Error reading: {e}")
        else:
            print(f"   ❌ MISSING: {file}")
            missing.append(file)
    
    return missing

if __name__ == "__main__":
    missing_files = check_specific_files()
    if missing_files:
        print(f"\n❌ Missing files: {missing_files}")
    else:
        print("\n🎉 All pipeline files found!")