
from pathlib import Path
from datetime import datetime
import shutil

source = Path("results")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
destination = Path("results_backup") / timestamp

destination.mkdir(parents=True, exist_ok=True)

for file in source.iterdir():
    if file.is_file():
        shutil.copy2(file, destination / file.name)
        print(f"Backed up: {file.name}")

print(f"\nBackup completed: {destination}")
