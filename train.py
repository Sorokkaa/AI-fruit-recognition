import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model, Input, optimizers, callbacks
from tensorflow.keras.applications import EfficientNetB3
from PIL import Image
import colorsys
from sklearn.model_selection import train_test_split

# ==============================================================================
# --- 1. НАЛАШТУВАННЯ
# ==============================================================================
ROOT = "."
TRAIN_FOLDER = os.path.join(ROOT, "Training")
TEST_FOLDER = os.path.join(ROOT, "Test")
MODEL_PATH = os.path.join(ROOT, "fruits_multitask_model.keras")
LABEL_MAPS_PATH = os.path.join(ROOT, "label_maps.pkl")
CSV_PATH = os.path.join(ROOT, "fruits_class.csv")


IMG_SIZE = 128
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE


EPOCHS_HEAD = 3
EPOCHS_FINE = 10

# ==============================================================================
# --- 2. COLOR LOGIC ---
# ==============================================================================
BASE_COLORS = {
    "red": (0, 15), "orange": (15, 40), "yellow": (40, 70),
    "green": (70, 170), "blue": (170, 260), "purple": (260, 330),
    "red2": (330, 360)
}

def get_dominant_color(img_pil):
    img = img_pil.resize((50, 50))
    arr = np.array(img).astype(np.float32) / 255.0
    center_crop = arr[10:40, 10:40, :]
    mean_rgb = np.mean(center_crop, axis=(0, 1))
    h, s, v = colorsys.rgb_to_hsv(mean_rgb[0], mean_rgb[1], mean_rgb[2])
    h *= 360

    if v < 0.15: return "black"
    if s < 0.10 and v > 0.80: return "white"
    if (0 <= h <= 45) and (s > 0.3) and (0.20 <= v <= 0.65): return "brown"

    for name, (start, end) in BASE_COLORS.items():
        if start <= h < end: return name if name != "red2" else "red"
    return "other"

# ==============================================================================
# --- 3. DATA PREP ---
# ==============================================================================
def create_dataset_csv(csv_path=CSV_PATH):
    if os.path.exists(csv_path): return pd.read_csv(csv_path)
    print("⏳ Створюємо CSV...")
    rows = []
    for root_dir in [TRAIN_FOLDER, TEST_FOLDER]:
        if not os.path.isdir(root_dir): continue
        for dirpath, dirnames, filenames in os.walk(root_dir):
            if not dirnames and filenames:
                folder_name = os.path.basename(dirpath)
                fruit_label = folder_name.split()[0].capitalize()
                for fname in filenames:
                    if not fname.lower().endswith(('.jpg', '.png', '.jpeg')): continue
                    fpath = os.path.join(dirpath, fname)
                    try:
                        img = Image.open(fpath).convert("RGB")
                        color_label = get_dominant_color(img)
                        rows.append({"path": fpath, "fruit": fruit_label, "color": color_label})
                    except Exception: pass
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df

def process_path(path, fruit_idx, color_idx):
    img_raw = tf.io.read_file(path)
    img = tf.image.decode_image(img_raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    return img, {'fruit_out': fruit_idx, 'color_out': color_idx}

def create_tf_dataset(df, fruit_map, color_map, is_train=True):
    paths = df['path'].values
    fruit_indices = df['fruit'].map(fruit_map).values
    color_indices = df['color'].map(color_map).values
    ds = tf.data.Dataset.from_tensor_slices((paths, fruit_indices, color_indices))
    ds = ds.map(process_path, num_parallel_calls=AUTOTUNE)
    if is_train: ds = ds.shuffle(buffer_size=1000)
    ds = ds.batch(BATCH_SIZE).prefetch(buffer_size=AUTOTUNE)
    return ds

# ==============================================================================
# --- 4. MODEL (EfficientNetB3) ---
# ==============================================================================
def build_model(num_fruits, num_colors):
    inp = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    x = layers.RandomFlip("horizontal_and_vertical")(inp)
    x = layers.RandomRotation(0.15)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomContrast(0.1)(x)

    base = EfficientNetB3(include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3), weights='imagenet')
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    f_branch = layers.Dense(512, activation='relu')(x)
    f_branch = layers.Dropout(0.4)(f_branch)
    fruit_out = layers.Dense(num_fruits, activation='softmax', name='fruit_out')(f_branch)

    c_branch = layers.Dense(128, activation='relu')(x)
    color_out = layers.Dense(num_colors, activation='softmax', name='color_out')(c_branch)

    return Model(inputs=inp, outputs=[fruit_out, color_out])

def get_backbone(model):
    for layer in model.layers:
        if 'efficientnet' in layer.name.lower(): return layer
    raise ValueError("Backbone not found")

# ==============================================================================
# --- 5. MAIN ---
# ==============================================================================
def main():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError: pass

    df = create_dataset_csv()
    if df.empty: return

    fruit_list = sorted(df['fruit'].unique())
    color_list = sorted(df['color'].unique())
    fruit2idx = {f: i for i, f in enumerate(fruit_list)}
    color2idx = {c: i for i, c in enumerate(color_list)}

    with open(LABEL_MAPS_PATH, "wb") as f:
        pickle.dump({"fruit2idx": fruit2idx, "color2idx": color2idx}, f)

    train_df, val_df = train_test_split(df, test_size=0.15, stratify=df['fruit'], random_state=42)
    train_ds = create_tf_dataset(train_df, fruit2idx, color2idx, is_train=True)
    val_ds = create_tf_dataset(val_df, fruit2idx, color2idx, is_train=False)

    model = build_model(len(fruit_list), len(color_list))

    losses = {'fruit_out': 'sparse_categorical_crossentropy', 'color_out': 'sparse_categorical_crossentropy'}
    metrics = {'fruit_out': 'accuracy', 'color_out': 'accuracy'}

    try: Optimizer = optimizers.AdamW
    except: Optimizer = optimizers.Adam

    cbs = [
        callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_loss'),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=1, min_lr=1e-7) # Швидше знижуємо для тесту
    ]

    print("\n--- TEST RUN: Stage 1 ---")
    model.compile(optimizer=Optimizer(1e-3), loss=losses, metrics=metrics)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=cbs)

    print("\n--- TEST RUN: Stage 2 (Full Unfreeze) ---")
    if os.path.exists(MODEL_PATH): model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    base_model = get_backbone(model)
    base_model.trainable = True

    model.compile(optimizer=Optimizer(1e-5), loss=losses, metrics=metrics)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=cbs)

    print("✨ Тест завершено. Якщо val_accuracy росте - код працює!")

if __name__ == "__main__":
    main()