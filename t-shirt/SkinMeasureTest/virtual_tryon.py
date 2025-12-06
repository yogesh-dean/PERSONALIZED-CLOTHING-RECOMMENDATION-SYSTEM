import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and resize image with error handling
def load_image(path, size=(256, 192)):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {path}")
    img = cv2.resize(img, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

# Dummy mask generator (replace with segmentation model for real use)
def generate_dummy_mask(img):
    mask = np.ones_like(img[:, :, 0]) * 255  # White mask
    return mask

# Warp clothing to match person image size
def warp_clothing(cloth_img, mask, target_shape):
    warped_cloth = cv2.resize(cloth_img, target_shape)
    warped_mask = cv2.resize(mask, target_shape)
    return warped_cloth, warped_mask

# Blend clothing onto person
def blend_images(person_img, warped_cloth, warped_mask):
    mask = warped_mask / 255.0
    mask = np.expand_dims(mask, axis=2)
    blended = person_img * (1 - mask) + warped_cloth * mask
    return blended.astype(np.uint8)

# Main function
def virtual_tryon(person_path, cloth_path):
    print("Loading images...")
    person_img = load_image(person_path)
    cloth_img = load_image(cloth_path)

    print("Generating mask and warping clothing...")
    cloth_mask = generate_dummy_mask(cloth_img)
    warped_cloth, warped_mask = warp_clothing(cloth_img, cloth_mask, (256, 192))

    print("Blending images...")
    result = blend_images(person_img, warped_cloth, warped_mask)

    print("Displaying result...")
    plt.figure(figsize=(10,4))
    plt.subplot(1,3,1)
    plt.imshow(person_img)
    plt.title("Person")
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.imshow(cloth_img)
    plt.title("Clothing")
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.imshow(result)
    plt.title("Try-On Result")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

# 🔧 Ask user for image paths
person_path = input("Enter full path to person image: ").strip()
cloth_path = input("Enter full path to clothing image: ").strip()

# Run the try-on
virtual_tryon(person_path, cloth_path)