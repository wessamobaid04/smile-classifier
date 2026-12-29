import os
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator


class CelebADatasetManager:
    """
    Creates and manages the CelebA smiling-detection dataset.

    If the real CelebA data is not available, a synthetic dataset
    of hand-drawn face images is generated automatically.
    """

    CLASS_NAMES = ['Not_Smiling', 'Smiling']

    def __init__(self, config):
        self.config      = config
        self.image_size  = config['IMAGE_SIZE']
        self.batch_size  = config['BATCH_SIZE']
        self.dataset_dir = config['DATASET_DIR']
        self.results_dir = config['RESULTS_DIR']
        self.seed        = config['RANDOM_SEED']

        self.train_dir = os.path.join(self.dataset_dir, 'train')
        self.val_dir   = os.path.join(self.dataset_dir, 'validation')
        self.test_dir  = os.path.join(self.dataset_dir, 'test')

        print("✅ CelebADatasetManager ready")

    # ----------------------------------------------------------
    # PUBLIC: Build dataset (generate if missing)
    # ----------------------------------------------------------
    def prepare(self, num_samples=1000):
        """
        Ensure the dataset exists on disk.
        If not found, generate a synthetic one.

        Args:
            num_samples (int): Total images to generate.

        Returns:
            dict: Counts per split.
        """
        if os.path.exists(self.train_dir):
            print("✅ Dataset already exists – skipping generation.")
            return None

        return self._generate_synthetic(num_samples)

    # ----------------------------------------------------------
    # PUBLIC: Create Keras generators
    # ----------------------------------------------------------
    def create_generators(self):
        """
        Build train / validation / test data generators.

        Returns:
            tuple: (train_gen, val_gen, test_gen)
        """
        print("\n" + "="*60)
        print("  CREATING DATA GENERATORS")
        print("="*60)

        # Training: with augmentation
        train_datagen = ImageDataGenerator(
            rescale          = 1.0 / 255.0,
            horizontal_flip  = True,
            rotation_range   = 15,
            brightness_range = [0.8, 1.2],
            zoom_range       = 0.1,
            width_shift_range  = 0.1,
            height_shift_range = 0.1,
            shear_range      = 0.1,
            fill_mode        = 'nearest',
        )

        # Val / Test: normalise only
        eval_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

        def _flow(datagen, directory, shuffle):
            return datagen.flow_from_directory(
                directory,
                target_size = self.image_size,
                batch_size  = self.batch_size,
                class_mode  = 'binary',
                shuffle     = shuffle,
                seed        = self.seed,
                color_mode  = 'rgb',
            )

        train_gen = _flow(train_datagen, self.train_dir,   shuffle=True)
        val_gen   = _flow(eval_datagen,  self.val_dir,     shuffle=False)
        test_gen  = _flow(eval_datagen,  self.test_dir,    shuffle=False)

        print(f"\n✅ Generators created:")
        print(f"   Train      : {train_gen.n} images")
        print(f"   Validation : {val_gen.n}   images")
        print(f"   Test       : {test_gen.n}   images")
        print(f"   Classes    : {train_gen.class_indices}")

        self._preview_augmentation(train_gen)
        return train_gen, val_gen, test_gen

    # ----------------------------------------------------------
    # PRIVATE: Synthetic dataset generation
    # ----------------------------------------------------------
    def _generate_synthetic(self, num_samples):
        print("\n" + "="*60)
        print("  GENERATING SYNTHETIC DATASET")
        print("="*60)

        splits = {
            'train':      int(num_samples * 0.70),
            'validation': int(num_samples * 0.20),
            'test':       num_samples - int(num_samples * 0.70)
                                      - int(num_samples * 0.20),
        }

        for split, count in splits.items():
            for cls in self.CLASS_NAMES:
                os.makedirs(
                    os.path.join(self.dataset_dir, split, cls),
                    exist_ok=True
                )

        total = 0
        for split, count in splits.items():
            print(f"\n📁 {split}  ({count} images)")
            for cls_idx, cls_name in enumerate(self.CLASS_NAMES):
                n = count // 2
                for i in range(n):
                    img = self._make_face(is_smiling=(cls_idx == 1),
                                          variation=i)
                    fname = f"{cls_name}_{split}_{i:04d}.jpg"
                    img.save(os.path.join(
                        self.dataset_dir, split, cls_name, fname
                    ), 'JPEG', quality=85)
                    total += 1
                print(f"   ✅ {cls_name}: {n} images")

        print(f"\n✅ Total images generated: {total}")
        return splits

    def _make_face(self, is_smiling, variation):
        """Draw a simple synthetic face with smile / no-smile."""
        from PIL import ImageDraw
        rng  = np.random.RandomState(variation + (500 if is_smiling else 0))
        size = self.image_size[0]

        # Background
        bg   = tuple(rng.randint(80, 200, 3).tolist())
        img  = Image.new('RGB', (size, size), bg)
        draw = ImageDraw.Draw(img)

        # Skin tone
        skin = (int(rng.randint(200, 255)),
                int(rng.randint(170, 220)),
                int(rng.randint(140, 190)))

        m = size // 8
        draw.ellipse([m, m, size - m, size - m],
                     fill=skin,
                     outline=(skin[0]-30, skin[1]-30, skin[2]-30), width=2)

        # Eyes
        ey = size // 3
        for ex in [size // 3, 2 * size // 3]:
            es = size // 14
            draw.ellipse([ex-es, ey-es, ex+es, ey+es],
                         fill=(40, 40, 40))
            shine = max(2, es // 3)
            draw.ellipse([ex-shine, ey-shine, ex+shine, ey+shine],
                         fill=(255, 255, 255))

        # Mouth
        my   = int(size * 0.65)
        ml   = int(size * 0.35)
        mr   = int(size * 0.65)
        lip  = (min(255, skin[0] + 10),
                max(0, skin[1] - 60),
                max(0, skin[2] - 60))

        if is_smiling:
            draw.arc([ml, my - 15, mr, my + 15],
                     start=0, end=180, fill=lip, width=3)
            draw.ellipse([ml+10, my-5, mr-10, my+10],
                         fill=(250, 250, 250))
        else:
            draw.arc([ml, my - 10, mr, my + 20],
                     start=180, end=360, fill=lip, width=3)

        # Noise
        arr   = np.array(img).astype(np.float32)
        noise = rng.normal(0, 5, arr.shape)
        img   = Image.fromarray(
            np.clip(arr + noise, 0, 255).astype(np.uint8)
        )
        return img.resize(self.image_size, Image.LANCZOS)

    # ----------------------------------------------------------
    # PRIVATE: Augmentation preview
    # ----------------------------------------------------------
    def _preview_augmentation(self, generator):
        images, labels = next(generator)
        n = min(8, len(images))

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.patch.set_facecolor('#F8F9FA')
        fig.suptitle('🔄 Data Augmentation Examples',
                     fontsize=14, fontweight='bold', color='#2C3E50')

        for i, ax in enumerate(axes.flatten()[:n]):
            ax.imshow(images[i])
            lbl   = "😊 Smiling" if labels[i] == 1 else "😐 Not Smiling"
            color = '#27AE60' if labels[i] == 1 else '#E74C3C'
            ax.set_title(lbl, fontsize=10, fontweight='bold', color=color)
            ax.axis('off')

        plt.tight_layout(pad=2.0)
        path = os.path.join(self.results_dir, 'augmentation_examples.png')
        fig.savefig(path, dpi=120, bbox_inches='tight', facecolor='#F8F9FA')
        print(f"✅ Augmentation preview saved → {path}")
        plt.show()