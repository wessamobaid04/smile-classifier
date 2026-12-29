import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

# Detect environment
try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False


class ImageTransformer:
    """
    Handles image uploading and applying visual transformations.
    Supports both Google Colab and local environments.
    """

    def __init__(self, config):
        self.config    = config
        self.results_dir = config['RESULTS_DIR']

    # ----------------------------------------------------------
    # PUBLIC: Upload image from computer
    # ----------------------------------------------------------
    def upload_and_process(self):
        """
        Upload an image from the user's computer and apply all
        transformations (Grayscale, B&W, Cartoon).

        Returns:
            dict: All image versions as PIL and NumPy objects,
                  or None if upload fails.
        """
        print("\n" + "="*60)
        print("  IMAGE UPLOAD AND TRANSFORMATION")
        print("="*60)

        image_path = self._upload_image()

        if image_path is None:
            print("⚠️  No image uploaded → using demo image.")
            image_path = self._create_demo_image()

        return self._process_image(image_path)

    # ----------------------------------------------------------
    # PUBLIC: Process a local image path directly
    # ----------------------------------------------------------
    def process_from_path(self, image_path):
        """
        Load and transform an image that is already on disk.

        Args:
            image_path (str): Path to the image file.

        Returns:
            dict: All image versions.
        """
        return self._process_image(image_path)

    # ----------------------------------------------------------
    # PRIVATE: Upload logic (Colab vs local)
    # ----------------------------------------------------------
    def _upload_image(self):
        if IN_COLAB:
            return self._upload_colab()
        else:
            return self._upload_local()

    def _upload_colab(self):
        print("📤 Select an image from your computer …")
        print("   Supported: JPG · JPEG · PNG · BMP · WEBP")
        try:
            uploaded = files.upload()
            if not uploaded:
                return None

            filename  = list(uploaded.keys())[0]
            save_path = f"./uploaded_{filename}"
            with open(save_path, 'wb') as f:
                f.write(uploaded[filename])

            print(f"✅ Uploaded: {filename}  "
                  f"({len(uploaded[filename])/1024:.1f} KB)")
            return save_path

        except Exception as e:
            print(f"❌ Upload failed: {e}")
            return None

    def _upload_local(self):
        print("📂 Opening file dialog …")
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)

            path = filedialog.askopenfilename(
                title="Select an Image File",
                filetypes=[
                    ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                    ("All Files",   "*.*"),
                ]
            )
            root.destroy()

            if path:
                print(f"✅ Selected: {os.path.basename(path)}")
                return path

        except Exception as e:
            print(f"⚠️  File dialog error: {e}")

        return None

    # ----------------------------------------------------------
    # PRIVATE: Apply all transformations
    # ----------------------------------------------------------
    def _process_image(self, image_path):
        """Load image and produce all four versions."""
        print(f"\n🔄 Processing: {os.path.basename(image_path)}")

        # --- Load original ---
        original_pil = Image.open(image_path).convert('RGB')
        original_np  = np.array(original_pil)
        print(f"   Size : {original_pil.size}  |  Mode: {original_pil.mode}")

        # --- Grayscale ---
        gray_pil = original_pil.convert('L')
        gray_np  = np.array(gray_pil)

        # --- Black & White (Otsu) ---
        _, bw_np = cv2.threshold(
            gray_np, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        bw_pil = Image.fromarray(bw_np)

        # --- Cartoon ---
        cartoon_np  = self._cartoon_effect(original_np)
        cartoon_pil = Image.fromarray(cartoon_np)

        versions = {
            'original':      original_pil,
            'original_np':   original_np,
            'grayscale':     gray_pil,
            'grayscale_np':  gray_np,
            'black_white':   bw_pil,
            'black_white_np': bw_np,
            'cartoon':       cartoon_pil,
            'cartoon_np':    cartoon_np,
        }

        # Display everything
        self._show_transformations(versions)
        self._show_histograms(original_np, gray_np)

        return versions

    # ----------------------------------------------------------
    # PRIVATE: Cartoon effect
    # ----------------------------------------------------------
    def _cartoon_effect(self, rgb_np):
        """
        Convert an RGB image to a cartoon-style image.

        Steps:
          1. Grayscale → median blur → adaptive threshold (edges)
          2. Bilateral filter × 3  (smooth colour regions)
          3. Combine edges + colour
        """
        bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

        # Edge mask
        gray      = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.medianBlur(gray, 7)
        edges     = cv2.adaptiveThreshold(
            gray_blur, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            blockSize=9, C=9
        )

        # Smooth colour
        color = bgr.copy()
        for _ in range(3):
            color = cv2.bilateralFilter(color, d=9,
                                        sigmaColor=75, sigmaSpace=75)

        # Merge
        edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        cartoon   = cv2.bitwise_and(color, edges_3ch)
        return cv2.cvtColor(cartoon, cv2.COLOR_BGR2RGB)

    # ----------------------------------------------------------
    # PRIVATE: Display helpers
    # ----------------------------------------------------------
    def _show_transformations(self, v):
        """Show 2×2 grid: Original · Grayscale · B&W · Cartoon."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.patch.set_facecolor('#F8F9FA')
        fig.suptitle(
            '🖼️  Image Transformation Results',
            fontsize=16, fontweight='bold', color='#2C3E50', y=0.98
        )

        panels = [
            (axes[0, 0], v['original_np'],    None,   '📷 Original Image',       '#27AE60', 'RGB Color'),
            (axes[0, 1], v['grayscale_np'],   'gray', '🔲 Grayscale Image',       '#8E44AD', 'Single Channel'),
            (axes[1, 0], v['black_white_np'], 'gray', '⬛ Black & White (Binary)', '#2C3E50', 'Otsu Threshold'),
            (axes[1, 1], v['cartoon_np'],     None,   '🎨 Cartoon Effect',        '#E74C3C', 'Bilateral + Edges'),
        ]

        for ax, img, cmap, title, color, info in panels:
            ax.imshow(img, cmap=cmap)
            ax.set_title(title, fontsize=13, fontweight='bold',
                         color=color, pad=10)
            ax.axis('off')
            ax.text(0.02, 0.02, info,
                    transform=ax.transAxes, fontsize=8, color='white',
                    bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))

        plt.tight_layout(pad=2.0)
        self._save_and_show(fig, 'image_transformations.png')

    def _show_histograms(self, rgb_np, gray_np):
        """Plot RGB and grayscale intensity histograms."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor('#F8F9FA')
        fig.suptitle('📊 Color Histogram Analysis',
                     fontsize=14, fontweight='bold', color='#2C3E50')

        # RGB histogram
        for i, (c, label) in enumerate(
            zip(['red','green','blue'],
                ['Red Channel','Green Channel','Blue Channel'])
        ):
            axes[0].hist(rgb_np[:, :, i].ravel(), bins=256,
                         color=c, alpha=0.5, label=label)
        axes[0].set_title('Original RGB – Color Histogram',
                           fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Pixel Intensity (0-255)')
        axes[0].set_ylabel('Frequency')
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        # Grayscale histogram
        mean_val = gray_np.mean()
        axes[1].hist(gray_np.ravel(), bins=256, color='gray',
                     alpha=0.7, label='Grayscale')
        axes[1].axvline(mean_val, color='red', linestyle='--',
                         linewidth=2, label=f'Mean = {mean_val:.1f}')
        axes[1].set_title('Grayscale – Intensity Histogram',
                           fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Pixel Intensity (0-255)')
        axes[1].set_ylabel('Frequency')
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        plt.tight_layout(pad=2.0)
        self._save_and_show(fig, 'color_histograms.png')

    def _save_and_show(self, fig, filename):
        path = os.path.join(self.results_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches='tight',
                    facecolor='#F8F9FA')
        print(f"✅ Saved → {path}")
        plt.show()

    # ----------------------------------------------------------
    # PRIVATE: Demo image generator
    # ----------------------------------------------------------
    def _create_demo_image(self):
        """Create a simple synthetic face image for testing."""
        from PIL import ImageDraw
        size = 200
        img  = Image.new('RGB', (size, size), (150, 180, 200))
        draw = ImageDraw.Draw(img)

        draw.ellipse([30, 20, 170, 180],
                     fill=(255, 210, 170), outline=(180, 140, 100), width=2)
        draw.ellipse([28, 15, 172, 100], fill=(80, 50, 20))
        draw.ellipse([32, 22, 168, 95],  fill=(255, 210, 170))
        draw.ellipse([60, 65,  85,  85], fill=(40, 40, 40))
        draw.ellipse([115, 65, 140,  85], fill=(40, 40, 40))
        draw.ellipse([65, 68,  73,  76], fill=(255, 255, 255))
        draw.ellipse([120, 68, 128,  76], fill=(255, 255, 255))
        draw.ellipse([93, 100, 107, 115],
                     fill=(230, 180, 140), outline=(180, 130, 100))
        draw.arc([70, 115, 130, 155], start=0, end=180,
                 fill=(180, 80, 80), width=4)

        img  = img.resize(self.config['IMAGE_SIZE'], Image.LANCZOS)
        path = os.path.join(self.results_dir, 'demo_face.png')
        img.save(path)
        print(f"✅ Demo image created → {path}")
        return path