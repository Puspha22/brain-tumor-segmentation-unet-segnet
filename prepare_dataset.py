import os
import csv
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load the gender information from data.csv
csv_path = 'kaggle_3m/data.csv'
try:
    df = pd.read_csv(csv_path)
    logger.info(f"Successfully loaded data from {csv_path}")
except FileNotFoundError:
    logger.error(f"Error: {csv_path} not found")
    raise
except pd.errors.EmptyDataError:
    logger.error(f"Error: {csv_path} is empty")
    raise
except Exception as e:
    logger.error(f"Error reading {csv_path}: {e}")
    raise

# Filter and prepare patient folders by gender
df = df.dropna(subset=['gender'])
df['gender'] = df['gender'].astype(int)

male_folders = df[df['gender'] == 1]['Patient'].tolist()
female_folders = df[df['gender'] == 2]['Patient'].tolist()

# Split into training and testing sets
male_train, male_test = train_test_split(male_folders, test_size=5, random_state=42)
female_train, female_test = train_test_split(female_folders, test_size=5, random_state=42)

train_folders = male_train + female_train
test_folders = male_test + female_test

# Split training folders into training and validation sets at patient level (prevents data leakage)
train_folders, validation_folders = train_test_split(train_folders, test_size=0.2, random_state=42)

logger.info(f"Training patients: {len(train_folders)}")
logger.info(f"Validation patients: {len(validation_folders)}")
logger.info(f"Test patients: {len(test_folders)}")

train_paths = []
validation_paths = []
test_paths = []

# Function to check if a mask indicates a tumor
def has_tumor(mask_path):
    """
    Check if a mask image contains a tumor (non-empty mask).
    
    Args:
        mask_path: Path to the mask image file
    
    Returns:
        bool: True if mask contains tumor, False otherwise
    """
    try:
        if not os.path.exists(mask_path):
            logger.warning(f"Mask file not found: {mask_path}")
            return False
        mask = Image.open(mask_path)
        return mask.getbbox() is not None
    except Exception as e:
        logger.error(f"Error reading mask {mask_path}: {e}")
        return False

# Base path to the dataset
base_path = 'kaggle_3m'

# Process folders and balance images
for folder in os.listdir(base_path):
    folder_path = os.path.join(base_path, folder)
    
    if not os.path.isdir(folder_path):
        continue

    # Extract the prefix before the last underscore
    folder_prefix = "_".join(folder.split("_")[:3])

    # Skip folders not in train, validation, or test sets
    if folder_prefix not in train_folders and folder_prefix not in validation_folders and folder_prefix not in test_folders:
        continue

    # Determine the gender and get patient metadata
    gender = 1 if folder_prefix in male_folders else 2  # 1 = Male, 2 = Female
    
    # Get patient metadata from dataframe (age, etc.)
    age = None
    patient_row = df[df['Patient'] == folder_prefix]
    if not patient_row.empty and 'age_at_initial_pathologic' in patient_row.columns:
        age_val = patient_row['age_at_initial_pathologic'].iloc[0]
        # Convert to numeric, handling NaN values
        try:
            age = float(age_val) if pd.notna(age_val) else None
        except (ValueError, TypeError):
            age = None
    
    tumor_images = []
    non_tumor_images = []

    for file in os.listdir(folder_path):
        if file.endswith('.tif') and not file.endswith('_mask.tif'):
            image_path = os.path.join(folder_path, file)
            # Use os.path.splitext for robust path handling
            base_path_no_ext = os.path.splitext(image_path)[0]
            mask_path = f"{base_path_no_ext}_mask.tif"
            
            # Only process if mask file exists
            if not os.path.exists(mask_path):
                logger.warning(f"Mask not found for {image_path}, skipping...")
                continue
            
            # Store: (image_path, type, gender, patient_id, age)
            if has_tumor(mask_path):
                tumor_images.append((image_path, 'Tumor', gender, folder_prefix, age))
            else:
                non_tumor_images.append((image_path, 'Non-Tumor', gender, folder_prefix, age))

    # Balance tumor and non-tumor images
    if tumor_images:
        # For Validation and Test sets, create a balanced set for realistic evaluation
        min_count = min(len(tumor_images), len(non_tumor_images))
        balanced_images = tumor_images[:min_count] + non_tumor_images[:min_count]

        # Assign to appropriate split based on patient level (prevents data leakage)
        if folder_prefix in train_folders:
            # For TRAINING, only add images that HAVE tumors.
            # This forces the model to learn the "hard" task.
            train_paths.extend(tumor_images)
        elif folder_prefix in validation_folders:
            # For VALIDATION, add the balanced set.
            validation_paths.extend(balanced_images)
        elif folder_prefix in test_folders:
            # For TEST, add the balanced set.
            test_paths.extend(balanced_images)

# Note: Train/validation split is now done at patient level above to prevent data leakage
# This ensures images from the same patient don't appear in both training and validation sets
logger.info(f"Total training images: {len(train_paths)}")
logger.info(f"Total validation images: {len(validation_paths)}")
logger.info(f"Total test images: {len(test_paths)}")

# Function to save paths to a CSV file
def save_paths_to_csv(file_path, paths):
    """
    Save image paths and metadata to a CSV file.
    
    Args:
        file_path: Path where the CSV file will be saved
        paths: List of tuples containing (image_path, type, gender, patient_id, age)
    """
    try:
        with open(file_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Image Path', 'Type', 'Gender', 'Patient', 'Age'])
            writer.writerows(paths)
        logger.info(f"Successfully saved {len(paths)} paths to {file_path}")
    except Exception as e:
        logger.error(f"Error saving to {file_path}: {e}")
        raise

# Save the paths to CSV files
try:
    save_paths_to_csv('train_paths.csv', train_paths)
    save_paths_to_csv('validation_paths.csv', validation_paths)
    save_paths_to_csv('test_paths.csv', test_paths)
    logger.info("Training, validation, and test paths with gender saved successfully!")
except Exception as e:
    logger.error(f"Error saving CSV files: {e}")
    raise
