import tensorflow as tf
from tensorflow.keras import layers, models
import pandas as pd
import numpy as np
import math
import os
import logging
import random
from sklearn.metrics import jaccard_score, f1_score
from PIL import Image
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load dataset paths with error handling
try:
    train_paths = pd.read_csv("train_paths.csv")
    validation_paths = pd.read_csv("validation_paths.csv")
    test_paths = pd.read_csv("test_paths.csv")
    logger.info(f"Loaded {len(train_paths)} training, {len(validation_paths)} validation, and {len(test_paths)} test images")
except FileNotFoundError as e:
    logger.error(f"Error: Required CSV file not found: {e}")
    logger.error("Please run preprocess_1.py first to generate the CSV files.")
    raise
except Exception as e:
    logger.error(f"Error loading CSV files: {e}")
    raise

# Function to load and preprocess images
def load_image(path, target_size=(256, 256)):
    """
    Load and preprocess an image for model input.
    
    Args:
        path: Path to the image file
        target_size: Target size for resizing (width, height)
    
    Returns:
        Preprocessed image tensor with shape (target_size[0], target_size[1], 1)
    """
    try:
        image = Image.open(path).convert("L")  # Convert to grayscale
        image = image.resize(target_size)  # Resize to target size
        image_array = np.array(image) / 255.0  # Normalize to [0, 1]
        image_tensor = tf.expand_dims(tf.convert_to_tensor(image_array, dtype=tf.float32), axis=-1)  # Add channel dimension
        return image_tensor
    except Exception as e:
        logger.error(f"Error loading image {path}: {e}")
        raise

# Function to load and preprocess masks
def load_mask(path, target_size=(256, 256)):
    """
    Load and preprocess a MASK for model input.
    
    Args:
        path: Path to the mask file
        target_size: Target size for resizing (width, height)
    
    Returns:
        Preprocessed mask tensor with shape (target_size[0], target_size[1], 1)
        and values of 0.0 or 1.0.
    """
    try:
        image = Image.open(path).convert("L")  # Convert to grayscale
        image = image.resize(target_size)
        image_array = np.array(image)
        
        # THIS IS THE FIX:
        # Threshold the mask to be strictly 0 or 1, not 0-255 or 0-1 floats.
        # This handles masks that are 0/1 or 0/255.
        image_array = (image_array > 0.5).astype(np.float32) 
        
        image_tensor = tf.expand_dims(tf.convert_to_tensor(image_array, dtype=tf.float32), axis=-1)
        return image_tensor
    except Exception as e:
        logger.error(f"Error loading mask {path}: {e}")
        raise

def augment(image, mask):
    """
    Applies the same random augmentations to both image and mask
    using Python's random module to avoid graph errors.
    """
    # Randomly flip left-right
    if random.random() > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    # Randomly flip up-down
    if random.random() > 0.5:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)
    
    # Randomly rotate 0, 90, 180, or 270 degrees
    k = random.randint(0, 3) # Get a random number from 0, 1, 2, or 3
    image = tf.image.rot90(image, k=k)
    mask = tf.image.rot90(mask, k=k)
        
    return image, mask

# Data generator for training and validation
def data_generator(df, batch_size=16, target_size=(256, 256), shuffle=True):
    """
    Data generator for training and validation.
    
    Args:
        df: DataFrame with image paths
        batch_size: Batch size
        target_size: Target image size
        shuffle: Whether to shuffle data between epochs
    
    Yields:
        Tuple of (images, masks) batches
    """
    while True:
        # Shuffle data at the beginning of each epoch
        if shuffle:
            df = df.sample(frac=1).reset_index(drop=True)
        
        for i in range(0, len(df), batch_size):
            batch_df = df.iloc[i:i+batch_size]
            images, masks = [], []

            for _, row in batch_df.iterrows():
                try:
                    image = load_image(row['Image Path'], target_size=target_size)
                    # Use os.path.splitext for robust path handling
                    mask_path = os.path.splitext(row['Image Path'])[0] + '_mask.tif'
                    
                    if not os.path.exists(mask_path):
                        logger.warning(f"Mask not found for {row['Image Path']}, skipping...")
                        continue
                    
                    mask = load_mask(mask_path, target_size=target_size)
                    if shuffle:
                          image, mask = augment(image, mask)
                    images.append(image)
                    masks.append(mask)
                except Exception as e:
                    logger.error(f"Error processing {row['Image Path']}: {e}")
                    continue
            
            # Skip empty batches
            if len(images) == 0:
                continue

            yield np.array(images), np.array(masks)

# U-Net model
def build_unet(input_shape=(256, 256, 1)):
    """
    Build U-Net model with Batch Normalization and Dropout.
    """
    inputs = layers.Input(shape=input_shape)

    # Encoder
    conv1 = layers.Conv2D(64, (3, 3), padding='same')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.Activation('relu')(conv1)
    conv1 = layers.Dropout(0.1)(conv1)  # <-- NEW
    pool1 = layers.MaxPooling2D((2, 2))(conv1)

    conv2 = layers.Conv2D(128, (3, 3), padding='same')(pool1)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.Activation('relu')(conv2)
    conv2 = layers.Dropout(0.1)(conv2)  # <-- NEW
    pool2 = layers.MaxPooling2D((2, 2))(conv2)

    # Bottleneck
    conv3 = layers.Conv2D(256, (3, 3), padding='same')(pool2)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.Activation('relu')(conv3)
    conv3 = layers.Dropout(0.1)(conv3)  # <-- NEW

    # Decoder
    up1 = layers.UpSampling2D((2, 2))(conv3)
    concat1 = layers.Concatenate()([up1, conv2])
    conv4 = layers.Conv2D(128, (3, 3), padding='same')(concat1)
    conv4 = layers.BatchNormalization()(conv4)
    conv4 = layers.Activation('relu')(conv4)
    conv4 = layers.Dropout(0.1)(conv4)  # <-- NEW

    up2 = layers.UpSampling2D((2, 2))(conv4)
    concat2 = layers.Concatenate()([up2, conv1])
    conv5 = layers.Conv2D(64, (3, 3), padding='same')(concat2)
    conv5 = layers.BatchNormalization()(conv5)
    conv5 = layers.Activation('relu')(conv5)
    conv5 = layers.Dropout(0.1)(conv5)  # <-- NEW

    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(conv5)

    return models.Model(inputs, outputs)

# SegNet model
def build_segnet(input_shape=(256, 256, 1)):
    """
    Build SegNet model with Batch Normalization and Dropout.
    """
    inputs = layers.Input(shape=input_shape)

    # Encoder
    conv1 = layers.Conv2D(64, (3, 3), padding='same')(inputs)
    conv1 = layers.BatchNormalization()(conv1)
    conv1 = layers.Activation('relu')(conv1)
    conv1 = layers.Dropout(0.1)(conv1)  # <-- NEW
    pool1 = layers.MaxPooling2D((2, 2), padding='same')(conv1)

    conv2 = layers.Conv2D(128, (3, 3), padding='same')(pool1)
    conv2 = layers.BatchNormalization()(conv2)
    conv2 = layers.Activation('relu')(conv2)
    conv2 = layers.Dropout(0.1)(conv2)  # <-- NEW
    pool2 = layers.MaxPooling2D((2, 2), padding='same')(conv2)

    conv3 = layers.Conv2D(256, (3, 3), padding='same')(pool2)
    conv3 = layers.BatchNormalization()(conv3)
    conv3 = layers.Activation('relu')(conv3)
    conv3 = layers.Dropout(0.1)(conv3)  # <-- NEW
    pool3 = layers.MaxPooling2D((2, 2), padding='same')(conv3)

    # Decoder
    up1 = layers.UpSampling2D((2, 2))(pool3)
    conv4 = layers.Conv2D(256, (3, 3), padding='same')(up1)
    conv4 = layers.BatchNormalization()(conv4)
    conv4 = layers.Activation('relu')(conv4)
    conv4 = layers.Dropout(0.1)(conv4)  # <-- NEW

    up2 = layers.UpSampling2D((2, 2))(conv4)
    conv5 = layers.Conv2D(128, (3, 3), padding='same')(up2)
    conv5 = layers.BatchNormalization()(conv5)
    conv5 = layers.Activation('relu')(conv5)
    conv5 = layers.Dropout(0.1)(conv5)  # <-- NEW

    up3 = layers.UpSampling2D((2, 2))(conv5)
    conv6 = layers.Conv2D(64, (3, 3), padding='same')(up3)
    conv6 = layers.BatchNormalization()(conv6)
    conv6 = layers.Activation('relu')(conv6)
    conv6 = layers.Dropout(0.1)(conv6)  # <-- NEW

    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(conv6)

    return models.Model(inputs, outputs)

# Custom loss and metrics with PER-IMAGE calculation

def dice_loss(y_true, y_pred, smooth=1e-6):
    """
    Dice loss, averaged over the batch (per-image calculation).
    """
    # Sum over axes 1, 2, 3 (H, W, C) to get one score PER IMAGE
    numerator = 2 * tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3]) + smooth
    denominator = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3]) + smooth
    
    # Average the loss over all images in the batch
    return tf.reduce_mean(1 - numerator / denominator)

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Dice coefficient, averaged over the batch (per-image calculation).
    """
    # Sum over axes 1, 2, 3 (H, W, C) to get one score PER IMAGE
    numerator = 2 * tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3]) + smooth
    denominator = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3]) + smooth
    
    # Average the metric over all images in the batch
    return tf.reduce_mean(numerator / denominator)

def iou_score(y_true, y_pred, smooth=1e-6):
    """
    IoU score, averaged over the batch (per-image calculation).
    """
    # Sum over axes 1, 2, 3 (H, W, C) to get one score PER IMAGE
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3]) + smooth
    union = tf.reduce_sum(y_true + y_pred - y_true * y_pred, axis=[1, 2, 3]) + smooth
    
    # Average the metric over all images in the batch
    return tf.reduce_mean(intersection / union)

def combined_loss(y_true, y_pred):
    """
    Combined weighted loss, averaged over the batch.
    """
    dice = dice_loss(y_true, y_pred) # This is now the batch-averaged scalar
    
    # Calculate BCE and average it over all pixels AND the batch
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    bce = tf.reduce_mean(bce) 
    
    return (0.7 * dice) + (0.3 * bce)

# Train and save the model
def train_and_save_model(model, train_data, val_data, save_path, epochs=50, batch_size=16):
    """
    Train and save the model.
    
    Args:
        model: Model to train
        train_data: Training data DataFrame
        val_data: Validation data DataFrame
        save_path: Path to save the model
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    # Use combined loss for better segmentation performance
    model.compile(
        optimizer='adam',
        loss=combined_loss,
        metrics=['accuracy', dice_coefficient, iou_score]
    )

    # Handle TensorFlow version compatibility for EarlyStopping
    tf_version = tf.__version__
    if tf_version >= '2.11.0':
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
            ModelCheckpoint(filepath=save_path, save_best_only=True, monitor='val_loss', verbose=1)
        ]
    else:
        # For older TensorFlow versions
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, verbose=1),
            ModelCheckpoint(filepath=save_path, save_best_only=True, monitor='val_loss', verbose=1)
        ]

    # Calculate steps with ceiling division to avoid data loss
    steps_per_epoch = math.ceil(len(train_data) / batch_size)
    validation_steps = math.ceil(len(val_data) / batch_size)

    logger.info(f"Training model: {save_path}")
    logger.info(f"Steps per epoch: {steps_per_epoch}, Validation steps: {validation_steps}")
    logger.info(f"Training for {epochs} epochs with batch size {batch_size}")

    history = model.fit(
        data_generator(train_data, batch_size=batch_size, shuffle=True),
        validation_data=data_generator(val_data, batch_size=batch_size, shuffle=False),
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Load best weights saved by ModelCheckpoint
    model.load_weights(save_path)
    logger.info(f"Best model weights loaded from {save_path}")
    logger.info(f"Training completed. Final validation loss: {min(history.history['val_loss']):.4f}")

# Evaluate the model with batch processing
def evaluate_model(model, test_data, batch_size=16):
    """
    Evaluate the model on test data with batch processing to avoid memory issues.
    
    Args:
        model: Trained model
        test_data: Test data DataFrame
        batch_size: Batch size for evaluation
    """
    logger.info(f"Evaluating model on {len(test_data)} test images...")
    
    all_predictions = []
    all_labels = []
    
    # Process in batches to avoid memory issues
    for i in range(0, len(test_data), batch_size):
        batch_df = test_data.iloc[i:i+batch_size]
        batch_images = []
        batch_masks = []
        
        for _, row in batch_df.iterrows():
            try:
                image = load_image(row['Image Path'])
                # Use os.path.splitext for robust path handling
                mask_path = os.path.splitext(row['Image Path'])[0] + '_mask.tif'
                
                if not os.path.exists(mask_path):
                    logger.warning(f"Mask not found for {row['Image Path']}, skipping...")
                    continue
                
                mask = load_mask(mask_path)
                batch_images.append(image)
                batch_masks.append(mask)
            except Exception as e:
                logger.error(f"Error processing {row['Image Path']}: {e}")
                continue
        
        if len(batch_images) == 0:
            continue
        
        # Predict in batch
        batch_images = np.array(batch_images)
        batch_predictions = model.predict(batch_images, verbose=0)
        batch_predictions = (batch_predictions > 0.5).astype(np.int32)
        
        all_predictions.extend(batch_predictions)
        all_labels.extend(batch_masks)
    
    if len(all_predictions) == 0:
        logger.error("No valid predictions generated!")
        return
    
    # Calculate metrics
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    dice_scores = [
        f1_score(y_true.flatten(), y_pred.flatten(), zero_division=0)
        for y_true, y_pred in zip(all_labels, all_predictions)
    ]
    iou_scores = [
        jaccard_score(y_true.flatten(), y_pred.flatten(), zero_division=0)
        for y_true, y_pred in zip(all_labels, all_predictions)
    ]

    logger.info("=" * 60)
    logger.info("Evaluation Results:")
    logger.info(f"Average Dice Score: {np.mean(dice_scores):.4f} (std: {np.std(dice_scores):.4f})")
    logger.info(f"Average IoU Score: {np.mean(iou_scores):.4f} (std: {np.std(iou_scores):.4f})")
    logger.info(f"Min Dice: {np.min(dice_scores):.4f}, Max Dice: {np.max(dice_scores):.4f}")
    logger.info(f"Min IoU: {np.min(iou_scores):.4f}, Max IoU: {np.max(iou_scores):.4f}")
    logger.info("=" * 60)

# Train and evaluate U-Net
logger.info("=" * 60)
logger.info("Training U-Net Model")
logger.info("=" * 60)
unet_model = build_unet()
unet_model.summary()
train_and_save_model(unet_model, train_paths, validation_paths, "unet_model.keras", epochs=50, batch_size=16)

logger.info("\nEvaluating U-Net Model...")
unet_model = tf.keras.models.load_model(
    "unet_model.keras",
    custom_objects={
        'dice_coefficient': dice_coefficient,
        'iou_score': iou_score,
        'combined_loss': combined_loss,
        'dice_loss': dice_loss
    }
)
evaluate_model(unet_model, test_paths, batch_size=16)

# Train and evaluate SegNet
logger.info("\n" + "=" * 60)
logger.info("Training SegNet Model")
logger.info("=" * 60)
segnet_model = build_segnet()
segnet_model.summary()
train_and_save_model(segnet_model, train_paths, validation_paths, "segnet_model.keras", epochs=50, batch_size=16)

logger.info("\nEvaluating SegNet Model...")
segnet_model = tf.keras.models.load_model(
    "segnet_model.keras",
    custom_objects={
        'dice_coefficient': dice_coefficient,
        'iou_score': iou_score,
        'combined_loss': combined_loss,
        'dice_loss': dice_loss
    }
)
evaluate_model(segnet_model, test_paths, batch_size=16)

logger.info("\n" + "=" * 60)
logger.info("Training and Evaluation Complete!")
logger.info("=" * 60)
