import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)


class ModelEvaluator:
    """Evaluates and visually compares two trained models."""

    def __init__(self, config):
        self.config      = config
        self.results_dir = config['RESULTS_DIR']
        print("✅ ModelEvaluator ready")

    # ----------------------------------------------------------
    # PUBLIC: Training history plot
    # ----------------------------------------------------------
    def plot_history(self, cnn_hist, tl_hist):
        """
        Plot accuracy and loss curves for both models side-by-side.

        Args:
            cnn_hist: History of CNN-from-scratch training.
            tl_hist:  History of Transfer Learning training.
        """
        print("\n📈 Plotting training history …")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.patch.set_facecolor('#F8F9FA')
        fig.suptitle(
            '📈 Training History  –  CNN vs Transfer Learning',
            fontsize=15, fontweight='bold', color='#2C3E50', y=0.98
        )

        C  = '#3498DB'   # blue  → CNN
        TL = '#E74C3C'   # red   → TL

        panels = [
            (axes[0,0], 'accuracy',     'val_accuracy',
             'Training Accuracy',   'Accuracy'),
            (axes[0,1], 'accuracy',     'val_accuracy',
             'Validation Accuracy', 'Accuracy',  True),
            (axes[1,0], 'loss',         'val_loss',
             'Training Loss',       'Loss (BCE)'),
            (axes[1,1], 'loss',         'val_loss',
             'Validation Loss',     'Loss (BCE)', True),
        ]

        for args in panels:
            ax, key, vkey, title, ylabel = args[:5]
            use_val = len(args) > 5

            data_key = vkey if use_val else key
            ax.plot(cnn_hist.history[data_key], color=C,  lw=2.5,
                    label='CNN Scratch', marker='o', ms=4, markevery=2)
            ax.plot(tl_hist.history[data_key],  color=TL, lw=2.5,
                    label='Transfer L.', marker='s', ms=4, markevery=2)

            ax.set_title(title, fontsize=13, fontweight='bold',
                         color='#2C3E50', pad=10)
            ax.set_xlabel('Epoch');  ax.set_ylabel(ylabel)
            ax.legend(fontsize=9);   ax.grid(True, alpha=0.3, ls='--')
            ax.set_facecolor('#FAFAFA')

            if 'Accuracy' in ylabel:
                ax.set_ylim([0, 1.05])

        plt.tight_layout(pad=2.5)
        self._save(fig, 'training_history.png')

    # ----------------------------------------------------------
    # PUBLIC: Evaluate one model on the test set
    # ----------------------------------------------------------
    def evaluate(self, model, test_gen, model_name):
        """
        Run inference on the full test set and compute metrics.

        Args:
            model:      Trained Keras model.
            test_gen:   Test data generator (shuffle=False).
            model_name: Display name string.

        Returns:
            dict: Metrics + raw predictions.
        """
        print(f"\n{'='*60}")
        print(f"  EVALUATING: {model_name}")
        print(f"{'='*60}")

        test_gen.reset()
        y_true, y_prob = [], []

        for _ in range(len(test_gen)):
            imgs, lbls = next(test_gen)
            preds = model.predict(imgs, verbose=0)
            y_true.extend(lbls)
            y_prob.extend(preds.flatten())

        y_true = np.array(y_true)
        y_prob = np.array(y_prob)
        y_pred = (y_prob > 0.5).astype(int)

        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = 0.5

        results = {
            'model_name': model_name,
            'accuracy':   accuracy_score(y_true, y_pred),
            'precision':  precision_score(y_true, y_pred, zero_division=0),
            'recall':     recall_score(y_true, y_pred, zero_division=0),
            'f1_score':   f1_score(y_true, y_pred, zero_division=0),
            'auc':        auc,
            'y_true':     y_true,
            'y_pred':     y_pred,
            'y_prob':     y_prob,
        }

        print(f"   Accuracy  : {results['accuracy']:.4f}")
        print(f"   Precision : {results['precision']:.4f}")
        print(f"   Recall    : {results['recall']:.4f}")
        print(f"   F1-Score  : {results['f1_score']:.4f}")
        print(f"   AUC-ROC   : {results['auc']:.4f}")
        print("\n" + classification_report(
            y_true, y_pred,
            target_names=['Not Smiling', 'Smiling'], digits=4
        ))
        return results

    # ----------------------------------------------------------
    # PUBLIC: Confusion matrices
    # ----------------------------------------------------------
    def plot_confusion_matrices(self, cnn_res, tl_res):
        """Plot side-by-side normalised confusion matrices."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.patch.set_facecolor('#F8F9FA')
        fig.suptitle('🎯 Confusion Matrices',
                     fontsize=14, fontweight='bold', color='#2C3E50')

        for ax, res, cmap, color in zip(
            axes,
            [cnn_res, tl_res],
            ['Blues', 'Reds'],
            ['#3498DB', '#E74C3C']
        ):
            cm   = confusion_matrix(res['y_true'], res['y_pred'])
            cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True)

            im = ax.imshow(cm_n, cmap=cmap, vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            classes = ['Not Smiling', 'Smiling']
            ax.set_xticks([0,1]); ax.set_xticklabels(classes, fontsize=11)
            ax.set_yticks([0,1]); ax.set_yticklabels(classes, fontsize=11)
            ax.set_xlabel('Predicted', fontsize=11)
            ax.set_ylabel('True',      fontsize=11)

            thresh = cm_n.max() / 2
            for i in range(2):
                for j in range(2):
                    ax.text(j, i,
                            f'{cm[i,j]}\n({cm_n[i,j]:.1%})',
                            ha='center', va='center',
                            fontsize=11, fontweight='bold',
                            color='white' if cm_n[i,j] > thresh else 'black')

            ax.set_title(
                f'{res["model_name"]}\nAcc: {res["accuracy"]:.2%}',
                fontsize=12, fontweight='bold', color=color, pad=10
            )

        plt.tight_layout(pad=2.5)
        self._save(fig, 'confusion_matrices.png')

    # ----------------------------------------------------------
    # PUBLIC: Model comparison dashboard
    # ----------------------------------------------------------
    def plot_comparison(self, cnn_res, tl_res):
        """Bar chart + radar + improvement % + summary table."""
        metrics  = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
        keys     = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        cnn_vals = [cnn_res[k] for k in keys]
        tl_vals  = [tl_res[k]  for k in keys]

        # Print table to console
        print(f"\n{'Metric':<15}{'CNN Scratch':>12}{'Transfer L.':>13}{'Winner':>12}")
        print("-" * 54)
        for m, c, t in zip(metrics, cnn_vals, tl_vals):
            w = 'TL ✅' if t > c + 1e-4 else ('CNN ✅' if c > t + 1e-4 else 'Tie ⚖️')
            print(f"{m:<15}{c:>12.4f}{t:>13.4f}{w:>12}")

        fig = plt.figure(figsize=(18, 12))
        fig.patch.set_facecolor('#F8F9FA')
        fig.suptitle(
            '🏆 Model Performance Comparison\n'
            'CNN from Scratch vs Transfer Learning (MobileNetV2)',
            fontsize=15, fontweight='bold', color='#2C3E50', y=0.98
        )

        C = '#3498DB'; TL = '#E74C3C'

        # ---- Bar chart ----------------------------------------
        ax1 = fig.add_subplot(2, 3, 1)
        ax1.set_facecolor('#FAFAFA')
        x = np.arange(len(metrics)); w = 0.35

        b1 = ax1.bar(x - w/2, cnn_vals, w, label='CNN Scratch',
                     color=C, alpha=0.85, edgecolor='white', lw=1.5)
        b2 = ax1.bar(x + w/2, tl_vals,  w, label='Transfer L.',
                     color=TL, alpha=0.85, edgecolor='white', lw=1.5)

        for bars, col in [(b1, C), (b2, TL)]:
            for bar in bars:
                h = bar.get_height()
                ax1.annotate(f'{h:.3f}',
                             xy=(bar.get_x() + bar.get_width()/2, h),
                             xytext=(0, 3), textcoords='offset points',
                             ha='center', fontsize=7,
                             fontweight='bold', color=col)

        ax1.set_xticks(x); ax1.set_xticklabels(metrics, fontsize=8, rotation=15)
        ax1.set_ylim([0, 1.15]); ax1.set_ylabel('Score')
        ax1.set_title('Performance Metrics', fontsize=11, fontweight='bold')
        ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3, axis='y', ls='--')

        # ---- Radar chart -------------------------------------
        ax2 = fig.add_subplot(2, 3, 2, projection='polar')
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]

        for vals, col, label, marker in [
            (cnn_vals, C,  'CNN Scratch',  'o'),
            (tl_vals,  TL, 'Transfer L.',  's'),
        ]:
            v = vals + vals[:1]
            ax2.plot(angles, v, marker+'-', lw=2, color=col, label=label)
            ax2.fill(angles, v, alpha=0.2, color=col)

        ax2.set_xticks(angles[:-1]); ax2.set_xticklabels(metrics, fontsize=9)
        ax2.set_ylim([0, 1])
        ax2.set_title('Radar Chart', fontsize=11, fontweight='bold', pad=20)
        ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)

        # ---- Improvement % -----------------------------------
        ax3 = fig.add_subplot(2, 3, 3)
        ax3.set_facecolor('#FAFAFA')
        imps   = [(t - c) / max(c, 1e-6) * 100
                  for t, c in zip(tl_vals, cnn_vals)]
        colors = ['#27AE60' if v >= 0 else '#E74C3C' for v in imps]

        bars = ax3.bar(metrics, imps, color=colors, alpha=0.8,
                       edgecolor='white', lw=1.5)
        ax3.axhline(0, color='black', lw=1.5)

        for bar, val in zip(bars, imps):
            ax3.annotate(f'{val:+.1f}%',
                         xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                         xytext=(0, 4 if val >= 0 else -14),
                         textcoords='offset points',
                         ha='center', fontsize=9, fontweight='bold')

        ax3.set_title('TL Improvement over CNN', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Improvement (%)')
        ax3.tick_params(axis='x', rotation=15)
        ax3.grid(True, alpha=0.3, axis='y', ls='--')

        # ---- Summary table -----------------------------------
        ax4 = fig.add_subplot(2, 1, 2)
        ax4.axis('off')
        headers   = ['Model', 'Accuracy', 'Precision',
                     'Recall', 'F1-Score', 'AUC-ROC']
        rows = [
            ['CNN from Scratch'] + [f'{v:.4f}' for v in cnn_vals],
            ['Transfer Learning (MobileNetV2)'] + [f'{v:.4f}' for v in tl_vals],
        ]
        tbl = ax4.table(cellText=rows, colLabels=headers,
                        cellLoc='center', loc='center',
                        bbox=[0.05, 0.2, 0.9, 0.6])
        tbl.auto_set_font_size(False); tbl.set_fontsize(11)

        for (r, c), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_facecolor('#2C3E50')
                cell.set_text_props(color='white', fontweight='bold')
            elif r == 1:
                cell.set_facecolor('#EBF5FB')
            else:
                cell.set_facecolor('#FDEDEC')
            cell.set_edgecolor('#BDC3C7')

        ax4.set_title('📊 Performance Summary',
                      fontsize=12, fontweight='bold', color='#2C3E50', pad=10)

        plt.tight_layout(pad=2.0)
        self._save(fig, 'model_comparison.png')

    # ----------------------------------------------------------
    # PUBLIC: Predict on uploaded image
    # ----------------------------------------------------------
    def predict_uploaded(self, cnn_model, tl_model, image_versions):
        """
        Run both models on the uploaded image and visualise results.

        Args:
            cnn_model:      Trained CNN model.
            tl_model:       Trained TL model.
            image_versions: Dict produced by ImageTransformer.

        Returns:
            dict: Prediction details for both models.
        """
        print(f"\n{'='*60}")
        print("  PREDICTION ON UPLOADED IMAGE")
        print(f"{'='*60}")

        img = np.array(
            image_versions['original'].resize(self.config['IMAGE_SIZE'])
        ).astype(np.float32) / 255.0
        img_batch = np.expand_dims(img, axis=0)

        cnn_p = float(cnn_model.predict(img_batch, verbose=0)[0][0])
        tl_p  = float(tl_model.predict(img_batch, verbose=0)[0][0])

        def _fmt(p):
            lbl  = "😊 Smiling" if p > 0.5 else "😐 Not Smiling"
            conf = max(p, 1-p) * 100
            return lbl, conf

        cnn_lbl, cnn_conf = _fmt(cnn_p)
        tl_lbl,  tl_conf  = _fmt(tl_p)

        print(f"\n   CNN  → {cnn_lbl}  (p={cnn_p:.4f}, conf={cnn_conf:.1f}%)")
        print(f"   TL   → {tl_lbl}   (p={tl_p:.4f}, conf={tl_conf:.1f}%)")

        # Visualise
        fig, axes = plt.subplots(1, 3, figsize=(18, 7))
        fig.patch.set_facecolor('#F8F9FA')
        fig.suptitle('🔮 Prediction Results on Uploaded Image',
                     fontsize=15, fontweight='bold', color='#2C3E50')

        axes[0].imshow(image_versions['original_np'])
        axes[0].set_title('📷 Uploaded Image', fontsize=12,
                           fontweight='bold', color='#27AE60')
        axes[0].axis('off')

        self._gauge(axes[1], cnn_p, cnn_lbl, 'CNN from Scratch', '#3498DB')
        self._gauge(axes[2], tl_p,  tl_lbl,
                    'Transfer Learning\n(MobileNetV2)', '#E74C3C')

        plt.tight_layout(pad=2.0)
        self._save(fig, 'prediction_results.png')

        return {
            'cnn_probability': cnn_p,   'cnn_label': cnn_lbl,
            'cnn_confidence':  cnn_conf,
            'tl_probability':  tl_p,    'tl_label':  tl_lbl,
            'tl_confidence':   tl_conf,
        }

    # ----------------------------------------------------------
    # PRIVATE: prediction gauge bar
    # ----------------------------------------------------------
    def _gauge(self, ax, prob, label, model_name, color):
        cats   = ['Not Smiling', 'Smiling']
        vals   = [1 - prob, prob]
        colors = (['#95A5A6', '#27AE60'] if prob > 0.5
                  else ['#E74C3C', '#95A5A6'])

        bars = ax.barh(cats, vals, color=colors,
                       alpha=0.85, height=0.4,
                       edgecolor='white', linewidth=2)

        for bar, v in zip(bars, vals):
            ax.text(min(v + 0.02, 0.95),
                    bar.get_y() + bar.get_height() / 2,
                    f'{v:.2%}', va='center', fontsize=12,
                    fontweight='bold', color='#2C3E50')

        ax.axvline(0.5, color='orange', lw=2, ls='--',
                   alpha=0.7, label='Threshold 0.5')
        ax.set_xlim([0, 1.15])
        ax.set_xlabel('Probability')
        ax.grid(True, alpha=0.3, axis='x', ls='--')
        ax.legend(fontsize=8, loc='lower right')
        ax.set_facecolor('#FAFAFA')

        icon = '😊' if prob > 0.5 else '😐'
        conf = max(prob, 1-prob) * 100
        ax.set_title(
            f'{model_name}\n{icon} {label}\nConf: {conf:.1f}%',
            fontsize=11, fontweight='bold', color=color, pad=10
        )

    # ----------------------------------------------------------
    # PRIVATE: save figure
    # ----------------------------------------------------------
    def _save(self, fig, filename):
        path = os.path.join(self.results_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches='tight',
                    facecolor='#F8F9FA')
        print(f"✅ Saved → {path}")
        plt.show()