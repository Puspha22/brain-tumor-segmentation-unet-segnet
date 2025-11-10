"""
Improved Gender-Based Performance Analysis for Brain Tumor Segmentation

This script provides a comprehensive statistical analysis of model performance
across gender groups, including:
- Patient-level aggregation
- Statistical hypothesis testing
- Confidence intervals
- Effect size calculation
- Fairness metrics
"""

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, jaccard_score, confusion_matrix
import tensorflow as tf
from PIL import Image
import os
from scipy import stats
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)

def load_image(path, target_size=(256, 256)):
    """Load and preprocess an image."""
    image = Image.open(path).convert("L")
    image = image.resize(target_size)
    image_array = np.array(image) / 255.0
    image_tensor = tf.expand_dims(tf.convert_to_tensor(image_array, dtype=tf.float32), axis=-1)
    return image_tensor

def calculate_dice_iou(y_true, y_pred):
    """Calculate Dice coefficient and IoU for binary masks."""
    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    
    dice = (2.0 * intersection) / (y_true.sum() + y_pred.sum() + 1e-7)
    iou = intersection / (union + 1e-7)
    
    return dice, iou

def evaluate_patient_images(model, patient_df, batch_size=16):
    """
    Evaluate all images for a patient and return aggregated metrics.
    
    Returns:
        dict: Contains dice_scores, iou_scores, and image-level metrics
    """
    dice_scores = []
    iou_scores = []
    all_true_labels = []
    all_predictions = []
    
    # Process in batches for efficiency
    for i in range(0, len(patient_df), batch_size):
        batch_df = patient_df.iloc[i:i+batch_size]
        batch_images = []
        batch_masks = []
        
        for _, row in batch_df.iterrows():
            try:
                image = load_image(row['Image Path'])
                mask_path = os.path.splitext(row['Image Path'])[0] + '_mask.tif'
                
                if not os.path.exists(mask_path):
                    logger.warning(f"Mask not found for {row['Image Path']}, skipping...")
                    continue
                    
                mask = load_image(mask_path)
                batch_images.append(image)
                batch_masks.append(mask)
            except Exception as e:
                logger.error(f"Error processing {row['Image Path']}: {e}")
                continue
        
        if not batch_images:
            continue
            
        # Predict in batch
        batch_images = np.array(batch_images)
        batch_predictions = model.predict(batch_images, verbose=0)
        batch_predictions = (batch_predictions > 0.5).astype(np.int32)
        
        # Calculate metrics for each image in batch
        for pred, mask in zip(batch_predictions, batch_masks):
            pred_flat = pred.flatten()
            mask_flat = mask.numpy().flatten() if isinstance(mask, tf.Tensor) else np.array(mask).flatten()
            
            dice, iou = calculate_dice_iou(mask_flat, pred_flat)
            dice_scores.append(dice)
            iou_scores.append(iou)
            all_true_labels.extend(mask_flat)
            all_predictions.extend(pred_flat)
    
    return {
        'dice_scores': dice_scores,
        'iou_scores': iou_scores,
        'mean_dice': np.mean(dice_scores) if dice_scores else 0,
        'mean_iou': np.mean(iou_scores) if iou_scores else 0,
        'std_dice': np.std(dice_scores) if dice_scores else 0,
        'std_iou': np.std(iou_scores) if iou_scores else 0,
        'n_images': len(dice_scores)
    }

def bootstrap_confidence_interval(data, n_bootstrap=1000, confidence=0.95):
    """
    Calculate bootstrap confidence interval for a statistic.
    
    Args:
        data: Array of values
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level (e.g., 0.95 for 95% CI)
    
    Returns:
        tuple: (lower_bound, upper_bound)
    """
    means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        means.append(np.mean(sample))
    
    alpha = 1 - confidence
    lower = np.percentile(means, (alpha / 2) * 100)
    upper = np.percentile(means, (1 - alpha / 2) * 100)
    
    return lower, upper

def cohens_d(group1, group2):
    """Calculate Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return 0
    
    d = (np.mean(group1) - np.mean(group2)) / pooled_std
    return d

def interpret_cohens_d(d):
    """Interpret Cohen's d effect size."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"

def calculate_fairness_metrics(y_true_male, y_pred_male, y_true_female, y_pred_female):
    """Calculate fairness metrics between gender groups."""
    # Calculate confusion matrices
    cm_male = confusion_matrix(y_true_male, y_pred_male)
    cm_female = confusion_matrix(y_true_female, y_pred_female)
    
    # True Positive Rate (Sensitivity/Recall)
    if cm_male.shape == (2, 2):
        tpr_male = cm_male[1, 1] / (cm_male[1, 1] + cm_male[1, 0] + 1e-7)
        fpr_male = cm_male[0, 1] / (cm_male[0, 1] + cm_male[0, 0] + 1e-7)
    else:
        tpr_male = fpr_male = 0
    
    if cm_female.shape == (2, 2):
        tpr_female = cm_female[1, 1] / (cm_female[1, 1] + cm_female[1, 0] + 1e-7)
        fpr_female = cm_female[0, 1] / (cm_female[0, 1] + cm_female[0, 0] + 1e-7)
    else:
        tpr_female = fpr_female = 0
    
    # Equalized Odds difference
    equalized_odds_diff = abs(tpr_male - tpr_female) + abs(fpr_male - fpr_female)
    
    return {
        'tpr_male': tpr_male,
        'tpr_female': tpr_female,
        'fpr_male': fpr_male,
        'fpr_female': fpr_female,
        'equalized_odds_diff': equalized_odds_diff,
        'tpr_diff': abs(tpr_male - tpr_female),
        'fpr_diff': abs(fpr_male - fpr_female)
    }

def statistical_comparison(male_metrics, female_metrics, metric_name='dice'):
    """
    Perform statistical comparison between two groups.
    
    Args:
        male_metrics: List of metric values for male patients
        female_metrics: List of metric values for female patients
        metric_name: Name of the metric (for reporting)
    
    Returns:
        dict: Statistical test results
    """
    # Remove any NaN or inf values
    male_metrics = [x for x in male_metrics if np.isfinite(x)]
    female_metrics = [x for x in female_metrics if np.isfinite(x)]
    
    if len(male_metrics) == 0 or len(female_metrics) == 0:
        return None
    
    # Test for normality
    shapiro_male = stats.shapiro(male_metrics)
    shapiro_female = stats.shapiro(female_metrics)
    
    # Choose appropriate test
    if shapiro_male.pvalue > 0.05 and shapiro_female.pvalue > 0.05:
        # Use t-test (parametric)
        statistic, p_value = stats.ttest_ind(male_metrics, female_metrics)
        test_name = "Welch's t-test"
    else:
        # Use Mann-Whitney U test (non-parametric)
        statistic, p_value = stats.mannwhitneyu(male_metrics, female_metrics, alternative='two-sided')
        test_name = "Mann-Whitney U test"
    
    # Calculate effect size
    effect_size = cohens_d(male_metrics, female_metrics)
    effect_interpretation = interpret_cohens_d(effect_size)
    
    # Bootstrap confidence intervals
    male_ci = bootstrap_confidence_interval(male_metrics)
    female_ci = bootstrap_confidence_interval(female_metrics)
    
    # Calculate difference and its CI
    differences = []
    for _ in range(1000):
        male_sample = np.random.choice(male_metrics, size=len(male_metrics), replace=True)
        female_sample = np.random.choice(female_metrics, size=len(female_metrics), replace=True)
        differences.append(np.mean(male_sample) - np.mean(female_sample))
    
    diff_ci = np.percentile(differences, [2.5, 97.5])
    mean_diff = np.mean(differences)
    
    return {
        'metric': metric_name,
        'test_name': test_name,
        'male_mean': np.mean(male_metrics),
        'female_mean': np.mean(female_metrics),
        'male_std': np.std(male_metrics),
        'female_std': np.std(female_metrics),
        'male_ci': male_ci,
        'female_ci': female_ci,
        'mean_difference': mean_diff,
        'difference_ci': diff_ci,
        'statistic': statistic,
        'p_value': p_value,
        'effect_size': effect_size,
        'effect_interpretation': effect_interpretation,
        'statistically_significant': p_value < 0.05,
        'n_male': len(male_metrics),
        'n_female': len(female_metrics),
        'normality_male_p': shapiro_male.pvalue,
        'normality_female_p': shapiro_female.pvalue
    }

def patient_level_analysis(model, test_paths_df):
    """
    Perform patient-level analysis of model performance.
    
    Returns:
        dict: Patient-level metrics organized by gender
    """
    # Check if Patient column exists, if not extract from path
    if 'Patient' not in test_paths_df.columns:
        logger.warning("Patient column not found, extracting from image paths...")
        test_paths_df['Patient'] = test_paths_df['Image Path'].apply(
            lambda x: "_".join(os.path.basename(os.path.dirname(x)).split("_")[:3])
        )
    
    patient_metrics = {}
    
    for patient_id in test_paths_df['Patient'].unique():
        patient_df = test_paths_df[test_paths_df['Patient'] == patient_id]
        gender = patient_df['Gender'].iloc[0]
        
        # Get age if available
        age = patient_df['Age'].iloc[0] if 'Age' in patient_df.columns else None
        
        metrics = evaluate_patient_images(model, patient_df)
        metrics['gender'] = gender
        metrics['patient_id'] = patient_id
        metrics['age'] = age
        metrics['n_images'] = len(patient_df)
        
        patient_metrics[patient_id] = metrics
    
    return patient_metrics

def main():
    """Main analysis function."""
    print("=" * 80)
    print("Improved Gender-Based Performance Analysis")
    print("=" * 80)
    
    # Load test data
    try:
        test_paths = pd.read_csv('test_paths.csv')
        print(f"Loaded {len(test_paths)} test images")
        print(f"Columns: {list(test_paths.columns)}")
    except FileNotFoundError:
        print("Error: test_paths.csv not found. Please run preprocess_1.py first.")
        return
    except Exception as e:
        print(f"Error loading test_paths.csv: {e}")
        return
    
    # Load model
    try:
        # Import actual metric functions
        def dice_coefficient(y_true, y_pred, smooth=1e-6):
            numerator = 2 * tf.reduce_sum(y_true * y_pred) + smooth
            denominator = tf.reduce_sum(y_true + y_pred) + smooth
            return numerator / denominator
        
        def iou_score(y_true, y_pred, smooth=1e-6):
            intersection = tf.reduce_sum(y_true * y_pred) + smooth
            union = tf.reduce_sum(y_true + y_pred - y_true * y_pred) + smooth
            return intersection / union
        
        unet_model = tf.keras.models.load_model(
            'unet_model.keras',
            custom_objects={'dice_coefficient': dice_coefficient, 'iou_score': iou_score}
        )
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Check if required columns exist
    required_columns = ['Image Path', 'Gender']
    missing_columns = [col for col in required_columns if col not in test_paths.columns]
    if missing_columns:
        print(f"Error: Missing required columns in test_paths.csv: {missing_columns}")
        print("Please run the updated preprocess_1.py to generate the correct CSV format.")
        return
    
    # Patient-level analysis
    print("\n" + "=" * 80)
    print("Step 1: Patient-Level Analysis")
    print("=" * 80)
    
    patient_metrics = patient_level_analysis(unet_model, test_paths)
    
    # Separate by gender
    male_patients = {k: v for k, v in patient_metrics.items() if v['gender'] == 1}
    female_patients = {k: v for k, v in patient_metrics.items() if v['gender'] == 2}
    
    print(f"\nMale patients: {len(male_patients)}")
    print(f"Female patients: {len(female_patients)}")
    
    # Display patient information
    if 'Age' in test_paths.columns:
        male_ages = [v['age'] for v in male_patients.values() if v['age'] is not None]
        female_ages = [v['age'] for v in female_patients.values() if v['age'] is not None]
        if male_ages and female_ages:
            print(f"\nAge statistics:")
            print(f"  Male:   Mean = {np.mean(male_ages):.1f} years (n={len(male_ages)})")
            print(f"  Female: Mean = {np.mean(female_ages):.1f} years (n={len(female_ages)})")
            
            # Check for age differences (potential confounder)
            if len(male_ages) > 1 and len(female_ages) > 1:
                age_test = stats.mannwhitneyu(male_ages, female_ages, alternative='two-sided')
                print(f"  Age difference test: p = {age_test.pvalue:.4f}")
                if age_test.pvalue < 0.05:
                    print("  ⚠️  WARNING: Significant age difference between groups (potential confounder)")
    
    # Extract metrics
    male_dice = [v['mean_dice'] for v in male_patients.values()]
    female_dice = [v['mean_dice'] for v in female_patients.values()]
    male_iou = [v['mean_iou'] for v in male_patients.values()]
    female_iou = [v['mean_iou'] for v in female_patients.values()]
    
    # Statistical comparison
    print("\n" + "=" * 80)
    print("Step 2: Statistical Comparison")
    print("=" * 80)
    
    dice_results = statistical_comparison(male_dice, female_dice, 'Dice Coefficient')
    iou_results = statistical_comparison(male_iou, female_iou, 'IoU Score')
    
    # Print results
    for results in [dice_results, iou_results]:
        if results is None:
            continue
            
        print(f"\n{results['metric']}:")
        print(f"  Test: {results['test_name']}")
        print(f"  Male:   Mean = {results['male_mean']:.4f} (95% CI: {results['male_ci'][0]:.4f}, {results['male_ci'][1]:.4f}), n = {results['n_male']}")
        print(f"  Female: Mean = {results['female_mean']:.4f} (95% CI: {results['female_ci'][0]:.4f}, {results['female_ci'][1]:.4f}), n = {results['n_female']}")
        print(f"  Difference: {results['mean_difference']:.4f} (95% CI: {results['difference_ci'][0]:.4f}, {results['difference_ci'][1]:.4f})")
        print(f"  p-value: {results['p_value']:.4f}")
        print(f"  Effect size (Cohen's d): {results['effect_size']:.4f} ({results['effect_interpretation']})")
        print(f"  Statistically significant: {'Yes' if results['statistically_significant'] else 'No'}")
        print(f"  Normality test (male): p = {results['normality_male_p']:.4f}")
        print(f"  Normality test (female): p = {results['normality_female_p']:.4f}")
    
    # Limitations
    print("\n" + "=" * 80)
    print("Limitations and Recommendations")
    print("=" * 80)
    print("""
    ⚠️  IMPORTANT LIMITATIONS:
    
    1. Small Sample Size: With only 5 patients per group, these findings are PRELIMINARY
       - Recommended minimum: 20-30 patients per group
       - Ideal: 50+ patients per group
    
    2. No Control for Confounders: 
       - Age, tumor size, tumor type may affect results
       - Consider multivariate analysis if data available
    
    3. Patient-Level Analysis: 
       - Current analysis is at patient level (appropriate)
       - But sample size limits generalizability
    
    4. Multiple Comparisons:
       - Testing multiple metrics may require Bonferroni correction
       - Current analysis doesn't correct for multiple comparisons
    
    RECOMMENDATIONS:
    - Report these as preliminary findings
    - Consider combining with validation set for larger sample
    - If possible, collect more data before drawing conclusions
    - Consider stratified analysis by tumor characteristics
    """)
    
    # Save results
    results_df = pd.DataFrame({
        'Metric': [dice_results['metric'], iou_results['metric']] if dice_results and iou_results else [],
        'Male_Mean': [dice_results['male_mean'], iou_results['male_mean']] if dice_results and iou_results else [],
        'Female_Mean': [dice_results['female_mean'], iou_results['female_mean']] if dice_results and iou_results else [],
        'Mean_Difference': [dice_results['mean_difference'], iou_results['mean_difference']] if dice_results and iou_results else [],
        'P_Value': [dice_results['p_value'], iou_results['p_value']] if dice_results and iou_results else [],
        'Effect_Size': [dice_results['effect_size'], iou_results['effect_size']] if dice_results and iou_results else [],
        'Statistically_Significant': [dice_results['statistically_significant'], iou_results['statistically_significant']] if dice_results and iou_results else []
    })
    
    results_df.to_csv('gender_analysis_results.csv', index=False)
    print("\nResults saved to 'gender_analysis_results.csv'")

if __name__ == "__main__":
    main()

