import os
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)


class TransferLearningModel:
    """
    MobileNetV2-based binary classifier fine-tuned for
    smiling detection on the CelebA dataset.
    """

    def __init__(self, input_shape, config):
        self.input_shape = input_shape
        self.config      = config
        self.model       = None
        self.base_model  = None
        self.history     = None
        print(f"✅ TransferLearningModel  |  base: MobileNetV2")

    # ----------------------------------------------------------
    # PUBLIC: build
    # ----------------------------------------------------------
    def build(self):
        """
        Load MobileNetV2, freeze it, and attach a custom head.

        Returns:
            tf.keras.Model: Compiled model.
        """
        print("\n" + "="*60)
        print("  BUILDING TRANSFER LEARNING MODEL")
        print("="*60)

        # ---- Base model (frozen) ----------------------------
        self.base_model = MobileNetV2(
            input_shape  = self.input_shape,
            include_top  = False,
            weights      = 'imagenet',
            pooling      = None,
        )
        self.base_model.trainable = False
        print(f"✅ MobileNetV2 loaded  |  "
              f"params: {self.base_model.count_params():,}  |  "
              f"all layers frozen")

        # ---- Custom head ------------------------------------
        inputs = tf.keras.Input(shape=self.input_shape, name='input')
        x = self.base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D(name='gap')(x)

        x = layers.Dense(256,         name='head_dense1')(x)
        x = layers.BatchNormalization(name='head_bn1')(x)
        x = layers.Activation('relu', name='head_relu1')(x)
        x = layers.Dropout(0.5,       name='head_drop1')(x)

        x = layers.Dense(128,         name='head_dense2')(x)
        x = layers.BatchNormalization(name='head_bn2')(x)
        x = layers.Activation('relu', name='head_relu2')(x)
        x = layers.Dropout(0.4,       name='head_drop2')(x)

        outputs = layers.Dense(1, activation='sigmoid',
                                name='output')(x)

        self.model = tf.keras.Model(inputs, outputs,
                                    name='TL_MobileNetV2')

        self._compile(self.config['LEARNING_RATE'])
        self.model.summary()
        self._print_param_count()
        return self.model

    # ----------------------------------------------------------
    # PUBLIC: train  (phase 1 + phase 2)
    # ----------------------------------------------------------
    def train(self, train_gen, val_gen):
        """
        Two-phase training routine.

        Args:
            train_gen: Keras training generator.
            val_gen:   Keras validation generator.

        Returns:
            Combined history object.
        """
        h1 = self._phase1(train_gen, val_gen)
        h2 = self._phase2(train_gen, val_gen)
        self.history = self._merge_histories(h1, h2)
        self._print_training_summary()
        return self.history

    # ----------------------------------------------------------
    # PRIVATE: phase 1 (frozen base)
    # ----------------------------------------------------------
    def _phase1(self, train_gen, val_gen):
        print("\n" + "="*60)
        print("  PHASE 1 – Train custom head only (base frozen)")
        print("="*60)

        ckpt = os.path.join(
            self.config['MODELS_DIR'], 'tl_phase1_best.h5'
        )
        epochs = max(5, self.config['EPOCHS_TRANSFER'] // 2)

        history = self.model.fit(
            train_gen,
            epochs          = epochs,
            validation_data = val_gen,
            callbacks       = self._callbacks(ckpt),
            verbose         = 1,
        )
        print(f"✅ Phase 1 done  |  "
              f"best val acc: {max(history.history['val_accuracy']):.4f}")
        return history

    # ----------------------------------------------------------
    # PRIVATE: phase 2 (fine-tune last 30 layers)
    # ----------------------------------------------------------
    def _phase2(self, train_gen, val_gen):
        print("\n" + "="*60)
        print("  PHASE 2 – Fine-tune last 30 base layers")
        print("="*60)

        # Unfreeze last 30 layers
        self.base_model.trainable = True
        freeze_until = len(self.base_model.layers) - 30
        for layer in self.base_model.layers[:freeze_until]:
            layer.trainable = False

        trainable = sum(
            tf.size(w).numpy() for w in self.model.trainable_weights
        )
        print(f"   Trainable params after unfreeze: {trainable:,}")

        # Lower LR for fine-tuning
        self._compile(self.config['LEARNING_RATE'] / 10)

        ckpt   = os.path.join(
            self.config['MODELS_DIR'], 'tl_best.h5'
        )
        epochs = self.config['EPOCHS_TRANSFER'] - \
                 max(5, self.config['EPOCHS_TRANSFER'] // 2)

        history = self.model.fit(
            train_gen,
            epochs          = max(1, epochs),
            validation_data = val_gen,
            callbacks       = self._callbacks(ckpt),
            verbose         = 1,
        )
        print(f"✅ Phase 2 done  |  "
              f"best val acc: {max(history.history['val_accuracy']):.4f}")
        return history

    # ----------------------------------------------------------
    # PRIVATE: helpers
    # ----------------------------------------------------------
    def _compile(self, lr):
        self.model.compile(
            optimizer = Adam(lr),
            loss      = 'binary_crossentropy',
            metrics   = [
                'accuracy',
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
            ]
        )

    def _callbacks(self, ckpt_path):
        return [
            EarlyStopping(monitor='val_accuracy', patience=5,
                          restore_best_weights=True, verbose=1, mode='max'),
            ModelCheckpoint(ckpt_path, monitor='val_accuracy',
                            save_best_only=True, verbose=1, mode='max'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                              patience=3, min_lr=1e-9, verbose=1),
        ]

    def _merge_histories(self, h1, h2):
        combined = {
            k: h1.history[k] + h2.history[k]
            for k in h1.history
        }
        class _H:
            def __init__(self, d): self.history = d
        return _H(combined)

    def _print_param_count(self):
        total = self.model.count_params()
        train = sum(tf.size(w).numpy() for w in self.model.trainable_weights)
        print(f"\n📊 Total params     : {total:,}")
        print(f"   Trainable params : {train:,}")
        print(f"   Frozen params    : {total - train:,}")

    def _print_training_summary(self):
        h = self.history.history
        print(f"\n{'='*50}")
        print("TRANSFER LEARNING – FINAL TRAINING SUMMARY")
        print(f"{'='*50}")
        print(f"Train  Accuracy : {h['accuracy'][-1]:.4f}")
        print(f"Val    Accuracy : {h['val_accuracy'][-1]:.4f}")
        print(f"Best   Val Acc  : {max(h['val_accuracy']):.4f}")
        print(f"Train  Loss     : {h['loss'][-1]:.4f}")
        print(f"Val    Loss     : {h['val_loss'][-1]:.4f}")
        print(f"Epochs trained  : {len(h['accuracy'])}")
        print(f"{'='*50}")