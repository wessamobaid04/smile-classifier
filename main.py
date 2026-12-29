import os
import numpy as np
import tensorflow as tf

# ---- Project modules ----------------------------------------
from config import CONFIG
from src import (
    ImageTransformer,
    CelebADatasetManager,
    CNNFromScratch,
    TransferLearningModel,
    ModelEvaluator,
)


def main():
    # ── Reproducibility ──────────────────────────────────────
    np.random.seed(CONFIG['RANDOM_SEED'])
    tf.random.set_seed(CONFIG['RANDOM_SEED'])

    print("\n" + "🌟"*30)
    print("\n   FACIAL ATTRIBUTE CLASSIFICATION")
    print("   CNN from Scratch  +  Transfer Learning")
    print("   CelebA Dataset  –  Smiling Detection")
    print("\n" + "🌟"*30)

    # =========================================================
    # STEP 1 – Upload image & show all transformations
    # =========================================================
    print("\n" + "="*60)
    print("  STEP 1: IMAGE UPLOAD & TRANSFORMATION")
    print("="*60)

    transformer    = ImageTransformer(CONFIG)
    image_versions = transformer.upload_and_process()

    # =========================================================
    # STEP 2 – Prepare dataset
    # =========================================================
    print("\n" + "="*60)
    print("  STEP 2: DATASET PREPARATION")
    print("="*60)

    dataset_manager = CelebADatasetManager(CONFIG)
    dataset_manager.prepare(num_samples=CONFIG['NUM_SAMPLES'])
    train_gen, val_gen, test_gen = dataset_manager.create_generators()

    input_shape = (*CONFIG['IMAGE_SIZE'], 3)   # (128, 128, 3)

    # =========================================================
    # STEP 3 – CNN from Scratch
    # =========================================================
    print("\n" + "="*60)
    print("  STEP 3: CNN FROM SCRATCH")
    print("="*60)

    cnn_builder = CNNFromScratch(input_shape, CONFIG)
    cnn_model   = cnn_builder.build()
    cnn_history = cnn_builder.train(train_gen, val_gen)

    # =========================================================
    # STEP 4 – Transfer Learning
    # =========================================================
    print("\n" + "="*60)
    print("  STEP 4: TRANSFER LEARNING (MobileNetV2)")
    print("="*60)

    tl_builder = TransferLearningModel(input_shape, CONFIG)
    tl_model   = tl_builder.build()
    tl_history = tl_builder.train(train_gen, val_gen)

    # =========================================================
    # STEP 5 – Evaluation & Comparison
    # =========================================================
    print("\n" + "="*60)
    print("  STEP 5: EVALUATION & COMPARISON")
    print("="*60)

    evaluator = ModelEvaluator(CONFIG)

    evaluator.plot_history(cnn_history, tl_history)

    cnn_results = evaluator.evaluate(cnn_model, test_gen, "CNN from Scratch")
    test_gen.reset()
    tl_results  = evaluator.evaluate(tl_model,  test_gen, "Transfer Learning")

    evaluator.plot_confusion_matrices(cnn_results, tl_results)
    evaluator.plot_comparison(cnn_results, tl_results)

    # =========================================================
    # STEP 6 – Predict on uploaded image
    # =========================================================
    print("\n" + "="*60)
    print("  STEP 6: PREDICT ON UPLOADED IMAGE")
    print("="*60)

    predictions = evaluator.predict_uploaded(
        cnn_model, tl_model, image_versions
    )

    # =========================================================
    # STEP 7 – Save final models
    # =========================================================
    print("\n" + "="*60)
    print("  STEP 7: SAVING MODELS")
    print("="*60)

    cnn_path = os.path.join(CONFIG['MODELS_DIR'], 'cnn_scratch_final.h5')
    tl_path  = os.path.join(CONFIG['MODELS_DIR'], 'tl_final.h5')

    cnn_model.save(cnn_path)
    tl_model.save(tl_path)
    print(f"✅ CNN model saved  → {cnn_path}")
    print(f"✅ TL  model saved  → {tl_path}")

    # =========================================================
    # FINAL SUMMARY
    # =========================================================
    print("\n" + "🏆"*30)
    print("\n   PROJECT COMPLETE – FINAL SUMMARY")
    print("\n" + "🏆"*30)

    print(f"""
╔══════════════════════════════════════════════════════════╗
║              PERFORMANCE COMPARISON                      ║
╠═══════════════════════╦══════════════╦═══════════════════╣
║ Model                 ║ Test Accuracy║ F1-Score          ║
╠═══════════════════════╬══════════════╬═══════════════════╣
║ CNN from Scratch      ║ {cnn_results['accuracy']:>10.2%}   ║ {cnn_results['f1_score']:>10.4f}        ║
║ Transfer Learning     ║ {tl_results['accuracy']:>10.2%}   ║ {tl_results['f1_score']:>10.4f}        ║
╚═══════════════════════╩══════════════╩═══════════════════╝

🔮 UPLOADED IMAGE PREDICTIONS:
   CNN  →  {predictions['cnn_label']:20s}  ({predictions['cnn_confidence']:.1f}% confident)
   TL   →  {predictions['tl_label']:20s}  ({predictions['tl_confidence']:.1f}% confident)

📁 SAVED FILES:
   Models   → {CONFIG['MODELS_DIR']}/
   Results  → {CONFIG['RESULTS_DIR']}/
     • image_transformations.png
     • color_histograms.png
     • augmentation_examples.png
     • training_history.png
     • confusion_matrices.png
     • model_comparison.png
     • prediction_results.png
""")

    return {
        'cnn_model':    cnn_model,
        'tl_model':     tl_model,
        'cnn_history':  cnn_history,
        'tl_history':   tl_history,
        'cnn_results':  cnn_results,
        'tl_results':   tl_results,
        'predictions':  predictions,
        'images':       image_versions,
    }


# ── Run ──────────────────────────────────────────────────────
if __name__ == '__main__':
    results = main()