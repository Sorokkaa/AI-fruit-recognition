import ttkbootstrap as ttk
from ttkbootstrap.constants import *
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tensorflow as tf
import pickle
import os

# ==============================================================================
# --- НАЛАШТУВАННЯ ---
# ==============================================================================
ROOT = "."
MODEL_PATH = Path(ROOT) / "fruits_multitask_model.keras"
LABEL_MAPS_PATH = Path(ROOT) / "label_maps.pkl"

IMG_SIZE = 128
RANDOM_COUNT = 15


model = None
fruit_idx_to_name = {}
color_idx_to_name = {}


# ==============================================================================
# --- ЗАВАНТАЖЕННЯ АКТИВІВ ---
# ==============================================================================
def load_assets():
    global model, fruit_idx_to_name, color_idx_to_name

    try:
        # 1. Завантаження моделі
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            print(f"✅ Модель завантажено: {MODEL_PATH}")
        else:
            messagebox.showerror("Помилка", f"Не знайдено файл моделі: {MODEL_PATH}")
            return False

        # 2. Завантаження мап (число -> назва)
        if os.path.exists(LABEL_MAPS_PATH):
            with open(LABEL_MAPS_PATH, 'rb') as f:
                label_maps = pickle.load(f)
                # Інвертуємо словники: {0: 'Apple', 1: 'Banana'}
                fruit_idx_to_name = {v: k for k, v in label_maps['fruit2idx'].items()}
                color_idx_to_name = {v: k for k, v in label_maps['color2idx'].items()}
            print("✅ Словники класів завантажено.")
        else:
            messagebox.showerror("Помилка", f"Не знайдено файл словників: {LABEL_MAPS_PATH}")
            return False

        return True
    except Exception as e:
        messagebox.showerror("Критична помилка", f"Не вдалося запустити систему:\n{e}")
        return False


def predict_image(image_path, model):

    if model is None:
        return "Error", "Error", "Model not loaded"

    try:
        # 1. Відкриваємо та конвертуємо в RGB (щоб прибрати прозорість png)
        img = Image.open(image_path).convert('RGB')

        # 2. Змінюємо розмір під стандарт моделі (128x128)
        img = img.resize((IMG_SIZE, IMG_SIZE))

        # 3. Нормалізація (0..1) та додавання batch dimension
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # 4. Прогноз
        predictions = model.predict(img_array, verbose=0)

        # 5. Декодування (найвищий стовпчик діаграми ймовірностей)
        fruit_index = np.argmax(predictions[0][0])  # Голова 1
        color_index = np.argmax(predictions[1][0])  # Голова 2

        predicted_fruit = fruit_idx_to_name.get(fruit_index, "Unknown")
        predicted_color = color_idx_to_name.get(color_index, "Unknown")

        return predicted_fruit, predicted_color, "Success"
    except Exception as e:
        print(f"Error predicting {image_path}: {e}")
        return "Error", "Error", str(e)


# ==============================================================================
# --- GUI (ГРАФІЧНИЙ ІНТЕРФЕЙС) ---
# ==============================================================================
class ModernFruitApp(ttk.Window):
    def __init__(self):
        super().__init__(themename="superhero")
        self.title("🍎 Система Розпізнавання Фруктів v1.0")
        self.geometry("1200x800")

        # Стан програми
        self.results = {}
        self.current_images = []
        self.current_attribute = tk.StringVar(value="fruit")  # За замовчуванням групуємо по фруктах
        self.images_cache = []  # Щоб картинки не зникали

        self.create_layout()

    def create_layout(self):
        # === ЛІВА ПАНЕЛЬ (МЕНЮ) ===
        sidebar = ttk.Frame(self, bootstyle="secondary", padding=20)
        sidebar.pack(side=LEFT, fill=Y)

        ttk.Label(sidebar, text="МЕНЮ КЕРУВАННЯ", font=("Helvetica", 12, "bold"), bootstyle="inverse-secondary").pack(
            pady=(0, 30))

        # Кнопки
        ttk.Button(sidebar, text="📂 Завантажити файли", bootstyle="info", command=self.load_files, width=22).pack(
            pady=10)
        ttk.Button(sidebar, text=f"🎲 Тестова вибірка", bootstyle="primary",
                   command=self.load_random_files, width=22).pack(pady=10)

        ttk.Separator(sidebar, orient=HORIZONTAL).pack(fill=X, pady=20)

        # Перемикач групування
        ttk.Label(sidebar, text="Режим відображення:", bootstyle="inverse-secondary").pack(anchor=W, pady=(0, 5))
        ttk.Radiobutton(sidebar, text="Групувати за Типом", variable=self.current_attribute, value="fruit",
                        command=self.refresh_display, bootstyle="info-toolbutton").pack(fill=X, pady=5)
        ttk.Radiobutton(sidebar, text="Групувати за Кольором", variable=self.current_attribute, value="color",
                        command=self.refresh_display, bootstyle="info-toolbutton").pack(fill=X, pady=5)

        ttk.Separator(sidebar, orient=HORIZONTAL).pack(fill=X, pady=20)
        ttk.Button(sidebar, text="🗑️ Очистити екран", bootstyle="danger-outline", command=self.clear_results,
                   width=22).pack(pady=10)

        # Статус бар
        self.status_label = ttk.Label(sidebar, text="Очікування дій...", font=("Arial", 9),
                                      bootstyle="inverse-secondary")
        self.status_label.pack(side=BOTTOM, pady=20)

        # === ПРАВА ПАНЕЛЬ (КОНТЕНТ) ===
        content_frame = ttk.Frame(self, padding=10)
        content_frame.pack(side=RIGHT, fill=BOTH, expand=True)

        self.notebook = ttk.Notebook(content_frame, bootstyle="primary")
        self.notebook.pack(fill=BOTH, expand=True)

        # Вкладки
        self.gallery_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.gallery_tab, text="🖼️ Галерея розпізнавання")

        self.chart_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.chart_tab, text="📊 Аналітичний графік")

        # Налаштування скролу для галереї
        self.setup_scroll_gallery()

    def setup_scroll_gallery(self):
        self.canvas = tk.Canvas(self.gallery_tab, bg='#2b3e50', highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self.gallery_tab, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        # Адаптивна ширина
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfig(self.canvas_window, width=e.width))

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def load_files(self):
        file_paths = filedialog.askopenfilenames(title="Оберіть фото фруктів",
                                                 filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if file_paths:
            self.process_new_images([Path(p) for p in file_paths])

    def load_random_files(self):
        all_images = []

        try:
            for folder in ["Training", "Test"]:
                folder_path = Path(ROOT) / folder
                if folder_path.exists():
                    all_images.extend(folder_path.glob('**/*.jpg'))
                    all_images.extend(folder_path.glob('**/*.png'))
        except Exception:
            pass

        if not all_images:
            messagebox.showwarning("Увага", "Папки з даними (Training/Test) не знайдено біля програми.")
            return

        count = min(RANDOM_COUNT, len(all_images))
        random_files = np.random.choice(all_images, size=count, replace=False)
        self.process_new_images(random_files)

    def process_new_images(self, new_paths):

        added = 0
        self.status_label.config(text="Нейромережа працює...")
        self.update()

        for path in new_paths:
            if path not in self.results:
                fruit, color, status = predict_image(path, model)

                if status == "Success":

                    if color == "brown":
                        print(f"Пропущено {path}: виявлено колір Brown")
                        continue
                        # ------------------------------------

                    self.results[path] = {'fruit': fruit, 'color': color}
                    self.current_images.append(path)

        self.refresh_display()

    def clear_results(self):
        self.results = {}
        self.current_images = []
        self.images_cache = []
        self.refresh_display()
        self.status_label.config(text="Галерею очищено")

    def refresh_display(self):
        # Очищення
        for widget in self.scrollable_frame.winfo_children(): widget.destroy()
        for widget in self.chart_tab.winfo_children(): widget.destroy()

        if not self.results:
            ttk.Label(self.scrollable_frame, text="Галерея порожня. Завантажте фото.", font=("Arial", 14)).pack(pady=50)
            return

        attr = self.current_attribute.get()
        grouped = {}
        chart_data = {}

        # Групування даних
        for path, data in self.results.items():
            key = data[attr]
            if key not in grouped: grouped[key] = []
            grouped[key].append((path, data))
            chart_data[key] = chart_data.get(key, 0) + 1

        # 1. Малювання карток
        row_idx = 0
        for group_name, items in grouped.items():
            # Заголовок групи
            header = ttk.Frame(self.scrollable_frame, bootstyle="secondary")
            header.pack(fill=X, pady=(15, 5), padx=10)
            ttk.Label(header, text=f" {group_name} (знайдено: {len(items)})", font=("Arial", 11, "bold"),
                      bootstyle="inverse-secondary").pack(side=LEFT, padx=5, pady=5)

            # Сітка для карток
            grid = ttk.Frame(self.scrollable_frame)
            grid.pack(fill=X, padx=15)

            col = 0
            MAX_COLS = 6  # Кількість фото в ряд
            for path, data in items:
                self.create_card(grid, path, data, row_idx, col)
                col += 1
                if col >= MAX_COLS:
                    col = 0
                    row_idx += 1
            row_idx += 1

        # 2. Малювання графіка
        self.draw_chart(chart_data)

    def create_card(self, parent, path, data, r, c):
        try:
            # Мініатюра
            pil_img = Image.open(path).resize((110, 110), Image.Resampling.LANCZOS)
            tk_img = ImageTk.PhotoImage(pil_img)
            self.images_cache.append(tk_img)


            card = ttk.Frame(parent, bootstyle="dark", padding=5)
            card.grid(row=r, column=c, padx=5, pady=5, sticky="nsew")

            # Картинка
            ttk.Label(card, image=tk_img, bootstyle="inverse-dark").pack(pady=(0, 5))




            main_text_label = tk.Label(card,
                                       text=data['fruit'],
                                       font=("Arial", 10, "bold"),
                                       fg="white",
                                       bg="#343a40")
            main_text_label.pack(fill=X, pady=(0, 2))


            sub_text_label = tk.Label(card,
                                      text=data['color'],
                                      font=("Arial", 9),
                                      fg="#adb5bd",
                                      bg="#343a40")
            sub_text_label.pack(fill=X)

        except Exception as e:
            print(f"Error creating card for {path}: {e}")
            pass

    def draw_chart(self, data):
        if not data: return
        names = list(data.keys())
        values = list(data.values())


        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(8, 5))


        bars = ax.bar(names, values, color='#17a2b8', edgecolor='white', alpha=0.9)

        ax.set_title(f"Статистика розпізнавання ({self.current_attribute.get()})", color="white", fontsize=12)
        ax.tick_params(axis='x', colors='white', rotation=45)
        ax.tick_params(axis='y', colors='white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylabel("Кількість об'єктів")

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.chart_tab)
        canvas.get_tk_widget().pack(fill=BOTH, expand=True, padx=20, pady=20)
        canvas.draw()


if __name__ == "__main__":
    if load_assets():
        app = ModernFruitApp()
        app.mainloop()