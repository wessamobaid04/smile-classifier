import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)


class CNNFromScratch:
    """Custom CNN for binary facial-attribute classification."""

    def __init__(self, input_shape, config):
        self.input_shape = input_shape
        self.config      = config
        self.model       = None
        self.history     = None
        print(f"✅ CNNFromScratch  |  input: {input_shape}")

    # ----------------------------------------------------------
    # PUBLIC: build
    # ----------------------------------------------------------
    def build(self):
        """
        Construct and compile the CNN.

        Returns:
            tf.keras.Model: Compiled model.
        """
        print("\n" + "="*60)
        print("  BUILDING CNN FROM SCRATCH")
        print("="*60)

        m = models.Sequential(name='CNN_From_Scratch')

        # ---- Block 1 ----------------------------------------
        m.add(layers.Conv2D(32, (3,3), padding='same',
                            input_shape=self.input_shape, name='conv1_1'))
        m.add(layers.BatchNormalization(name='bn1_1'))
        m.add(layers.Activation('relu',  name='relu1_1'))
        m.add(layers.Conv2D(32, (3,3), padding='same', name='conv1_2'))
        m.add(layers.BatchNormalization(name='bn1_2'))
        m.add(layers.Activation('relu',  name='relu1_2'))
        m.add(layers.MaxPooling2D((2,2), name='pool1'))
        m.add(layers.Dropout(0.25,       name='drop1'))

        # ---- Block 2 ----------------------------------------
        m.add(layers.Conv2D(64, (3,3), padding='same', name='conv2_1'))
        m.add(layers.BatchNormalization(name='bn2_1'))
        m.add(layers.Activation('relu',  name='relu2_1'))
        m.add(layers.Conv2D(64, (3,3), padding='same', name='conv2_2'))
        m.add(layers.BatchNormalization(name='bn2_2'))
        m.add(layers.Activation('relu',  name='relu2_2'))
        m.add(layers.MaxPooling2D((2,2), name='pool2'))
        m.add(layers.Dropout(0.25,       name='drop2'))

        # ---- Block 3 ----------------------------------------
        m.add(layers.Conv2D(128, (3,3), padding='same', name='conv3_1'))
        m.add(layers.BatchNormalization(name='bn3_1'))
        m.add(layers.Activation('relu',   name='relu3_1'))
        m.add(layers.Conv2D(128, (3,3), padding='same', name='conv3_2'))
        m.add(layers.BatchNormalization(name='bn3_2'))
        m.add(layers.Activation('relu',   name='relu3_2'))
        m.add(layers.MaxPooling2D((2,2),  name='pool3'))
        m.add(layers.Dropout(0.35,        name='drop3'))

        # ---- Block 4 ----------------------------------------
        m.add(layers.Conv2D(256, (3,3), padding='same', name='conv4_1'))
        m.add(layers.BatchNormalization(name='bn4_1'))
        m.add(layers.Activation('relu',   name='relu4_1'))
        m.add(layers.MaxPooling2D((2,2),  name='pool4'))
        m.add(layers.Dropout(0.35,        name='drop4'))

        # ---- Global pooling → Dense -------------------------
        m.add(layers.GlobalAveragePooling2D(name='gap'))

        m.add(layers.Dense(512,           name='fc1'))
        m.add(layers.BatchNormalization(  name='bn_fc1'))
        m.add(layers.Activation('relu',   name='relu_fc1'))
        m.add(layers.Dropout(0.50,        name='drop_fc1'))

        m.add(layers.Dense(128,           name='fc2'))
        m.add(layers.BatchNormalization(  name='bn_fc2'))
        m.add(layers.Activation('relu',   name='relu_fc2'))
        m.add(layers.Dropout(0.50,        name='drop_fc2'))

        # ---- Output -----------------------------------------
        m.add(layers.Dense(1, activation='sigmoid', name='output'))

        # ---- Compile ----------------------------------------
        m.compile(
            optimizer = Adam(self.config['LEARNING_RATE']),
            loss      = 'binary_crossentropy',
            metrics   = [
                'accuracy',
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
            ]
        )

        m.summary()
        self.model = m
        self._print_param_count()
        return m

    # ----------------------------------------------------------
    # PUBLIC: train
    # ----------------------------------------------------------
    def train(self, train_gen, val_gen):
        """
        Train the CNN with early stopping and LR scheduling.

        Args:
            train_gen: Keras training generator.
            val_gen:   Keras validation generator.

        Returns:
            History object.
        """
        print("\n" + "="*60)
        print("  TRAINING CNN FROM SCRATCH")
        print("="*60)

        ckpt_path = os.path.join(
            self.config['MODELS_DIR'], 'cnn_scratch_best.h5'
        )

        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=5,
                          restore_best_weights=True, verbose=1, mode='max'),
            ModelCheckpoint(ckpt_path, monitor='val_accuracy',
                            save_best_only=True, verbose=1, mode='max'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=3, min_lr=1e-7, verbose=1),
        ]

        self.history = self.model.fit(
            train_gen,
            epochs          = self.config['EPOCHS_CNN'],
            validation_data = val_gen,
            callbacks       = callbacks,
            verbose         = 1,
        )

        self._print_training_summary()
        return self.history

    # ----------------------------------------------------------
    # PRIVATE: helpers
    # ----------------------------------------------------------
    def _print_param_count(self):
        total = self.model.count_params()
        print(f"\n📊 Total parameters : {total:,}")
        print(f"   Approx size      : {total*4/1024/1024:.2f} MB")

    def _print_training_summary(self):
        h = self.history.history
        print(f"\n{'='*50}")
        print("CNN SCRATCH – FINAL TRAINING SUMMARY")
        print(f"{'='*50}")
        print(f"Train  Accuracy : {h['accuracy'][-1]:.4f}")
        print(f"Val    Accuracy : {h['val_accuracy'][-1]:.4f}")
        print(f"Best   Val Acc  : {max(h['val_accuracy']):.4f}")
        print(f"Train  Loss     : {h['loss'][-1]:.4f}")
        print(f"Val    Loss     : {h['val_loss'][-1]:.4f}")
        print(f"Epochs trained  : {len(h['accuracy'])}")
        print(f"{'='*50}")