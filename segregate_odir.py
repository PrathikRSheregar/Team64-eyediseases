from pathlib import Path
import pandas as pd
import shutil

# ============================================================
# ODIR-5K PATHS
# ============================================================

BASE = Path(__file__).resolve().parent

EXCEL_FILE = BASE / "data.xlsx"

TRAINING_DIR = BASE / "Training Images"
TESTING_DIR = BASE / "Testing Images"

OUTPUT_DIR = BASE / "4_classes"


# ============================================================
# OUTPUT CLASSES
# ============================================================

CLASSES = [
    "Cataract",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Normal",
]


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for class_name in CLASSES:
    (OUTPUT_DIR / class_name).mkdir(parents=True, exist_ok=True)


# ============================================================
# CHECK REQUIRED FILES/FOLDERS
# ============================================================

print("=" * 60)
print("ODIR-5K DATASET ORGANIZER")
print("=" * 60)

print()
print("Base directory:")
print(BASE)

print()
print("Checking files...")

if not EXCEL_FILE.exists():
    print("ERROR: data.xlsx was not found!")
    print(EXCEL_FILE)
    exit()

if not TRAINING_DIR.exists():
    print("ERROR: Training Images folder was not found!")
    print(TRAINING_DIR)
    exit()

if not TESTING_DIR.exists():
    print("ERROR: Testing Images folder was not found!")
    print(TESTING_DIR)
    exit()

print("data.xlsx              : FOUND")
print("Training Images        : FOUND")
print("Testing Images         : FOUND")


# ============================================================
# FIND ALL IMAGES
# ============================================================

print()
print("Scanning image folders...")

image_files = {}

valid_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


def scan_folder(folder):
    count = 0

    for file in folder.rglob("*"):

        if not file.is_file():
            continue

        if file.suffix.lower() not in valid_extensions:
            continue

        # Store filename in lowercase for easy matching
        filename = file.name.lower()

        image_files[filename] = file

        count += 1

    return count


training_count = scan_folder(TRAINING_DIR)
testing_count = scan_folder(TESTING_DIR)

print()
print(f"Training images found : {training_count}")
print(f"Testing images found  : {testing_count}")
print(f"Total images found    : {len(image_files)}")


if len(image_files) == 0:
    print()
    print("ERROR: No images were found.")
    print("The script cannot continue.")
    exit()


# ============================================================
# READ EXCEL
# ============================================================

print()
print("Reading data.xlsx...")

try:
    df = pd.read_excel(EXCEL_FILE)
except Exception as e:
    print()
    print("ERROR reading Excel file:")
    print(e)
    exit()


print(f"Excel rows: {len(df)}")


# ============================================================
# SHOW EXCEL COLUMNS
# ============================================================

print()
print("Excel columns:")

for column in df.columns:
    print(" -", column)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Left-Fundus",
    "Right-Fundus",
    "Left-Diagnostic Keywords",
    "Right-Diagnostic Keywords",
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    print()
    print("ERROR: Missing Excel columns:")

    for column in missing_columns:
        print(" -", column)

    exit()


# ============================================================
# CLASSIFICATION FUNCTION
# ============================================================

def classify_eye(keyword, row):

    keyword = str(keyword).lower().strip()

    # --------------------------------------------------------
    # Empty / invalid keyword
    # --------------------------------------------------------

    if keyword == "" or keyword == "nan":
        return None

    # --------------------------------------------------------
    # NORMAL
    # --------------------------------------------------------

    if keyword == "normal fundus":
        return "Normal"

    # --------------------------------------------------------
    # Detect target diseases
    # --------------------------------------------------------

    diseases = []

    # Cataract
    if "cataract" in keyword:
        diseases.append("Cataract")

    # Glaucoma
    if "glaucoma" in keyword:
        diseases.append("Glaucoma")

    # Diabetic Retinopathy
    #
    # ODIR column D indicates diabetic retinopathy.
    # We also require "retinopathy" in the diagnostic keyword.
    #
    # Hypertensive retinopathy is NOT considered
    # diabetic retinopathy.
    # --------------------------------------------------------

    try:
        diabetic_flag = int(row["D"])
    except:
        diabetic_flag = 0

    if (
        "retinopathy" in keyword
        and "hypertensive retinopathy" not in keyword
        and diabetic_flag == 1
    ):
        diseases.append("Diabetic Retinopathy")

    # --------------------------------------------------------
    # Only accept exactly one class
    # --------------------------------------------------------

    if len(diseases) == 1:
        return diseases[0]

    # Multiple diseases or unsupported disease
    return None


# ============================================================
# COUNTERS
# ============================================================

counts = {
    "Cataract": 0,
    "Diabetic Retinopathy": 0,
    "Glaucoma": 0,
    "Normal": 0,
}

missing_images = 0
excluded_images = 0
duplicate_images = 0

missing_examples = []
excluded_examples = []


# ============================================================
# PROCESS EXCEL
# ============================================================

print()
print("=" * 60)
print("PROCESSING DATA")
print("=" * 60)


for index, row in df.iterrows():

    # ========================================================
    # PROCESS LEFT AND RIGHT EYE SEPARATELY
    # ========================================================

    for side in ["Left", "Right"]:

        filename_column = f"{side}-Fundus"
        keyword_column = f"{side}-Diagnostic Keywords"

        filename = str(row[filename_column]).strip()
        keyword = str(row[keyword_column]).strip()

        # Skip invalid filename
        if filename == "" or filename.lower() == "nan":
            excluded_images += 1
            continue

        # ----------------------------------------------------
        # FIND IMAGE
        # ----------------------------------------------------

        source = image_files.get(filename.lower())

        if source is None:

            missing_images += 1

            if len(missing_examples) < 20:
                missing_examples.append(filename)

            continue

        # ----------------------------------------------------
        # DETERMINE CLASS
        # ----------------------------------------------------

        class_name = classify_eye(keyword, row)

        if class_name is None:

            excluded_images += 1

            if len(excluded_examples) < 20:
                excluded_examples.append(
                    f"{filename} -> {keyword}"
                )

            continue

        # ----------------------------------------------------
        # DESTINATION
        # ----------------------------------------------------

        destination = OUTPUT_DIR / class_name / source.name

        # ----------------------------------------------------
        # DUPLICATE CHECK
        # ----------------------------------------------------

        if destination.exists():

            duplicate_images += 1
            continue

        # ----------------------------------------------------
        # COPY IMAGE
        # ----------------------------------------------------

        shutil.copy2(source, destination)

        counts[class_name] += 1


# ============================================================
# FINAL RESULTS
# ============================================================

total_selected = sum(counts.values())


print()
print("=" * 60)
print("DATASET CREATED")
print("=" * 60)

print()

for class_name in CLASSES:

    print(
        f"{class_name:<25} {counts[class_name]}"
    )

print("-" * 60)

print(
    f"{'Total selected:':<25} {total_selected}"
)

print(
    f"{'Excluded:':<25} {excluded_images}"
)

print(
    f"{'Missing:':<25} {missing_images}"
)

print(
    f"{'Duplicates skipped:':<25} {duplicate_images}"
)


# ============================================================
# OUTPUT DIRECTORY COUNTS
# ============================================================

print()
print("=" * 60)
print("FINAL FOLDER COUNTS")
print("=" * 60)

for class_name in CLASSES:

    folder = OUTPUT_DIR / class_name

    actual_count = len(
        [
            file
            for file in folder.iterdir()
            if file.is_file()
        ]
    )

    print(
        f"{class_name:<25} {actual_count}"
    )


# ============================================================
# SHOW MISSING EXAMPLES
# ============================================================

if missing_examples:

    print()
    print("First missing image examples:")

    for filename in missing_examples:
        print(" ", filename)


# ============================================================
# SHOW EXCLUDED EXAMPLES
# ============================================================

if excluded_examples:

    print()
    print("First excluded image examples:")

    for item in excluded_examples:
        print(" ", item)


# ============================================================
# FINAL LOCATION
# ============================================================

print()
print("=" * 60)
print("DONE")
print("=" * 60)

print()
print("Dataset location:")
print(OUTPUT_DIR)

print()
print("Final structure:")

for class_name in CLASSES:
    print(
        f"4_classes\\{class_name}\\"
    )