import os
import numpy as np
import cv2
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, LSTM, TimeDistributed, Reshape
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt

# Config
IMG_SIZE = 224  # ViT and EfficientNet compatible
BATCH_SIZE = 32
N_CLUSTERS = 3  # For K-Means segmentation (healthy, diseased, background)
SEED = 42
DATA_DIR = "/kaggle/input/new-plant-diseases-dataset/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VALID_DIR = os.path.join(DATA_DIR, 'valid')

# 1. Data Generators with Augmentation
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_gen = datagen.flow_from_directory(TRAIN_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, class_mode='categorical', shuffle=True)
valid_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(VALID_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False)

NUM_CLASSES = train_gen.num_classes  # 38 classes

# 2. K-Means Segmentation Function
def kmeans_segmentation(image, n_clusters=N_CLUSTERS):
    # Convert to HSV for better color clustering
    hsv = cv2.cvtColor(image.astype('uint8'), cv2.COLOR_RGB2HSV)
    pixels = hsv.reshape(-1, 3)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
    labels = kmeans.fit_predict(pixels)
    
    # Reshape to image and create mask (assume cluster 0 is background, 1 healthy, 2 diseased)
    segmented = labels.reshape(hsv.shape[:2])
    mask = np.where(segmented == 2, 1, 0)  # Diseased cluster mask
    masked_image = image * np.expand_dims(mask, axis=-1)
    
    sil_score = silhouette_score(pixels, labels)
    print(f"Segmentation silhouette score: {sil_score:.4f}")
    
    return masked_image

# 3. Preprocess Dataset with Segmentation (Apply to batches)
def segmented_generator(generator):
    while True:
        images, labels = next(generator)
        segmented_images = np.array([kmeans_segmentation(img) for img in tqdm(images)])
        yield segmented_images, labels

train_seg_gen = segmented_generator(train_gen)
valid_seg_gen = segmented_generator(valid_gen)

# 4. Hybrid Model: EfficientNet (CNN) + ViT + LSTM for Forecasting
# First, CNN Feature Extractor
base_cnn = EfficientNetB3(include_top=False, weights='imagenet', input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_cnn.trainable = False

# ViT-like Transformer Layer (simple implementation)
def transformer_encoder(inputs, head_size=256, num_heads=4, ff_dim=512, dropout=0.1):
    x = tf.keras.layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
    x = Dropout(dropout)(x)
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(inputs + x)
    res = x
    x = Dense(ff_dim, activation='relu')(x)
    x = Dense(inputs.shape[-1])(x)
    x = Dropout(dropout)(x)
    return tf.keras.layers.LayerNormalization(epsilon=1e-6)(res + x)

# Build Hybrid Model
inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_cnn(inputs)
x = GlobalAveragePooling2D()(x)  # (None, 1536)
x = Reshape((1, -1))(x)  # For sequence (simulate time for forecasting)
x = transformer_encoder(x)  # ViT layer
x = LSTM(128, return_sequences=False)(x)  # Forecasting head (severity/progression)
class_output = Dense(NUM_CLASSES, activation='softmax', name='class_output')(x)
severity_output = Dense(3, activation='softmax', name='severity_output')(x)  # Low/Mid/High severity forecast

hybrid_model = Model(inputs, [class_output, severity_output])
hybrid_model.compile(
    optimizer=Adam(1e-4),
    loss={'class_output': 'categorical_crossentropy', 'severity_output': 'sparse_categorical_crossentropy'},
    metrics={'class_output': 'accuracy', 'severity_output': 'accuracy'}
)

# Note: For severity labels, simulate as np.random.randint(0, 3, size=labels.shape) or derive from class severity mapping in real use.

# 5. Train
early_stop = EarlyStopping(monitor='val_class_output_accuracy', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_class_output_accuracy', factor=0.5, patience=3)

# Assume severity_labels_train/valid derived (e.g., map classes to severity)
# For demo: Use same as class labels but remap to 0-2
history = hybrid_model.fit(
    train_seg_gen,
    steps_per_epoch=len(train_gen),
    validation_data=valid_seg_gen,
    validation_steps=len(valid_gen),
    epochs=20,
    callbacks=[early_stop, reduce_lr]
)

# 6. Evaluation and Visualization
# hybrid_model.evaluate(valid_seg_gen)
# For a sample image: Plot original, segmented, prediction

print("Framework training complete. In Smart Agro, integrate with IoT for real-time forecasting.")