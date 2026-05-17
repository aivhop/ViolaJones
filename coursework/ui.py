import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog
import cv2
from utils import imread_utf8, cv_to_ctk_image
from vision import find_faces, compare_images_sift

# Настройка глобального стиля приложения
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

# --- Класс для создания всплывающих подсказок ---
class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip_window = None
        # Привязываем события мыши: наведение и уход курсора
        self.widget.bind("<Enter>", self.show_tooltip)
        self.widget.bind("<Leave>", self.hide_tooltip)

    def show_tooltip(self, event=None):
        """Отрисовывает окно подсказки рядом с курсором"""
        x = self.widget.winfo_rootx() + 25
        y = self.widget.winfo_rooty() + 20

        self.tooltip_window = tk.Toplevel(self.widget)
        self.tooltip_window.wm_overrideredirect(True)  # Убираем системную рамку окна
        self.tooltip_window.wm_geometry(f"+{x}+{y}")

        label = tk.Label(self.tooltip_window, text=self.text, justify='left',
                         background="#2b2b2b", foreground="white",
                         relief='solid', borderwidth=1, font=("Arial", 11), padx=8, pady=5)
        label.pack()

    def hide_tooltip(self, event=None):
        """Удаляет окно подсказки"""
        if self.tooltip_window:
            self.tooltip_window.destroy()
            self.tooltip_window = None


# --- Главный класс приложения ---
class FaceSearchApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Виола-Джонс")
        self.geometry("1200x750")
        self.minsize(1000, 600)

        # Переменные для хранения исходных изображений (формат OpenCV)
        self.ref_cv_img = None
        self.group_cv_img = None

        self.setup_ui()

    def setup_ui(self):
        # === ЛЕВАЯ ПАНЕЛЬ (САЙДБАР) ===
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        ctk.CTkLabel(self.sidebar, text="Настройки", font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(20, 20))

        # --- 1. Ползунок: Строгость (minNeighbors) ---
        frame_neighbors = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_neighbors.pack(padx=20, fill="x")

        self.lbl_neighbors = ctk.CTkLabel(frame_neighbors, text="Строгость (minNeighbors): 5")
        self.lbl_neighbors.pack(side="left")

        info_neighbors = ctk.CTkLabel(frame_neighbors, text=" 🛈 ", text_color="#1f6aa5", cursor="hand2")
        info_neighbors.pack(side="left", padx=5)
        ToolTip(info_neighbors, "Отвечает за защиту от ложных лиц.\nЧем выше число, тем строже отбор.\nСнизьте, если лицо в тени или боком.")

        self.slider_neighbors = ctk.CTkSlider(self.sidebar, from_=1, to=20, number_of_steps=19,
                                              command=lambda v: self.lbl_neighbors.configure(text=f"Строгость (minNeighbors): {int(v)}"))
        self.slider_neighbors.set(5)
        self.slider_neighbors.pack(pady=(0, 15), padx=20, fill="x")


        # --- 2. Ползунок: Шаг масштаба (scaleFactor) ---
        frame_scale = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_scale.pack(padx=20, fill="x")

        self.lbl_scale = ctk.CTkLabel(frame_scale, text="Шаг (scaleFactor): 1.10")
        self.lbl_scale.pack(side="left")

        info_scale = ctk.CTkLabel(frame_scale, text=" 🛈 ", text_color="#1f6aa5", cursor="hand2")
        info_scale.pack(side="left", padx=5)
        ToolTip(info_scale, "Во сколько раз уменьшается фото при поиске.\n1.05 - точный, но медленный поиск.\n1.20 - быстрый, но может пропустить лица.")

        self.slider_scale = ctk.CTkSlider(self.sidebar, from_=1.01, to=1.5,
                                          command=lambda v: self.lbl_scale.configure(text=f"Шаг (scaleFactor): {v:.2f}"))
        self.slider_scale.set(1.1)
        self.slider_scale.pack(pady=(0, 15), padx=20, fill="x")


        # --- 3. Ползунок: Минимальный размер лица (minSize) ---
        frame_minsize = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_minsize.pack(padx=20, fill="x")

        self.lbl_minsize = ctk.CTkLabel(frame_minsize, text="Мин. размер: 30x30")
        self.lbl_minsize.pack(side="left")

        info_minsize = ctk.CTkLabel(frame_minsize, text=" 🛈 ", text_color="#1f6aa5", cursor="hand2")
        info_minsize.pack(side="left", padx=5)
        ToolTip(info_minsize, "Игнорирует объекты меньше этого размера.\nПолезно для отсева 'мусора' на фоне.\nЕсли лицо далеко от камеры - уменьшите.")

        self.slider_minsize = ctk.CTkSlider(self.sidebar, from_=10, to=150, number_of_steps=140,
                                            command=lambda v: self.lbl_minsize.configure(text=f"Мин. размер: {int(v)}x{int(v)}"))
        self.slider_minsize.set(30)
        self.slider_minsize.pack(pady=(0, 15), padx=20, fill="x")


        # --- 4. Ползунок: Порог SIFT ---
        frame_sift = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_sift.pack(padx=20, fill="x")

        self.lbl_sift = ctk.CTkLabel(frame_sift, text="Порог SIFT: 10")
        self.lbl_sift.pack(side="left")

        info_sift = ctk.CTkLabel(frame_sift, text=" 🛈 ", text_color="#1f6aa5", cursor="hand2")
        info_sift.pack(side="left", padx=5)
        ToolTip(info_sift, "Сколько уникальных точек должно совпасть,\nчтобы программа признала человека.\nЕсли находит некорректные совпадения - увеличьте порог.")

        self.slider_sift = ctk.CTkSlider(self.sidebar, from_=3, to=50, number_of_steps=47,
                                         command=lambda v: self.lbl_sift.configure(text=f"Порог SIFT: {int(v)}"))
        self.slider_sift.set(10)
        self.slider_sift.pack(pady=(0, 15), padx=20, fill="x") # Уменьшил отступ снизу

        # --- Кнопка сброса настроек ---
        self.btn_reset = ctk.CTkButton(self.sidebar, text="По умолчанию", fg_color="transparent",
                                       border_width=1, border_color="#3a3a3a", text_color="gray", hover_color="#2b2b2b",
                                       command=self.reset_to_defaults)
        self.btn_reset.pack(pady=(0, 20), padx=20, fill="x")


        # === КНОПКИ ЗАГРУЗКИ И ПОИСКА ===
        ctk.CTkButton(self.sidebar, text="1. Эталонное фото", command=self.load_reference).pack(pady=10, padx=20, fill="x")
        ctk.CTkButton(self.sidebar, text="2. Групповое фото", command=self.load_group).pack(pady=10, padx=20, fill="x")
        ctk.CTkButton(self.sidebar, text="3. НАЙТИ ЛИЦО", fg_color="#28a745", hover_color="#218838",
                      command=self.search_face, height=40, font=ctk.CTkFont(weight="bold")).pack(pady=(30, 10), padx=20, fill="x")

        # === ПРАВАЯ ОБЛАСТЬ (КАРТИНКИ И СТАТУС) ===
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.pack(side="right", fill="both", expand=True, padx=20, pady=20)

        self.images_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.images_frame.pack(fill="both", expand=True)

        self.ref_label = ctk.CTkLabel(self.images_frame, text="Нет эталона", fg_color="#2b2b2b", corner_radius=10)
        self.ref_label.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.group_label = ctk.CTkLabel(self.images_frame, text="Нет группы", fg_color="#2b2b2b", corner_radius=10)
        self.group_label.pack(side="right", fill="both", expand=True, padx=(10, 0))

        self.status_label = ctk.CTkLabel(self.main_frame, text="Ожидание...", font=ctk.CTkFont(size=14))
        self.status_label.pack(side="bottom", fill="x", pady=(20, 0))


    # --- ФУНКЦИИ ЛОГИКИ ИНТЕРФЕЙСА ---

    def reset_to_defaults(self):
        """Возвращает все ползунки и надписи к их исходным значениям"""
        # Сброс позиций ползунков
        self.slider_neighbors.set(5)
        self.slider_scale.set(1.1)
        self.slider_minsize.set(30)
        self.slider_sift.set(10)

        # Принудительное обновление текста над ползунками
        self.lbl_neighbors.configure(text="Строгость (minNeighbors): 5")
        self.lbl_scale.configure(text="Шаг (scaleFactor): 1.10")
        self.lbl_minsize.configure(text="Мин. размер: 30x30")
        self.lbl_sift.configure(text="Порог SIFT: 10")

    def load_reference(self):
        """Загрузка эталонного фото (поддерживает кириллицу и webp)"""
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp")])
        if path:
            self.ref_cv_img = imread_utf8(path)
            if self.ref_cv_img is not None:
                self._update_label(self.ref_cv_img, self.ref_label)
                self.status_label.configure(text="Эталон загружен.")

    def load_group(self):
        """Загрузка группового фото (поддерживает кириллицу и webp)"""
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp")])
        if path:
            self.group_cv_img = imread_utf8(path)
            if self.group_cv_img is not None:
                self._update_label(self.group_cv_img, self.group_label)
                self.status_label.configure(text="Группа загружена.")

    def _update_label(self, cv_img, label):
        """Конвертация матрицы OpenCV в картинку для интерфейса"""
        ctk_img = cv_to_ctk_image(cv_img)
        label.configure(image=ctk_img, text="")
        label.image = ctk_img

    def search_face(self):
        """Главный метод поиска: забирает данные UI и вызывает математику"""
        if self.ref_cv_img is None or self.group_cv_img is None:
            self.status_label.configure(text="Ошибка: Загрузите оба изображения!", text_color="#ff4c4c")
            return

        self.status_label.configure(text="Анализ...", text_color="white")
        self.update()  # Обновляем UI перед заморозкой потока вычислений

        # 1. Считываем параметры со всех 4 ползунков
        scale_val = float(self.slider_scale.get())
        neighbors_val = int(self.slider_neighbors.get())
        minsize_val = int(self.slider_minsize.get())
        sift_thresh = int(self.slider_sift.get())

        # 2. Передаем все параметры в алгоритм Виолы-Джонса
        faces = find_faces(self.group_cv_img, scale_val, neighbors_val, minsize_val)

        if len(faces) == 0:
            self.status_label.configure(text="Лица не найдены. Снизьте 'Строгость' или 'Мин. размер'.", text_color="#ffcc00")
            self._update_label(self.group_cv_img, self.group_label)
            return

        result_img = self.group_cv_img.copy()
        best_match, best_sim = None, 0

        # 3. Обработка найденных лиц
        for (x, y, w, h) in faces:
            face_crop = self.group_cv_img[y:y+h, x:x+w]
            sim = compare_images_sift(self.ref_cv_img, face_crop)

            # Рисуем рамку для всех лиц
            cv2.rectangle(result_img, (x, y), (x+w, y+h), (255, 165, 0), 2)

            # Проверка на лучшее совпадение с учетом порога
            if sim > best_sim and sim >= sift_thresh:
                best_sim, best_match = sim, (x, y, w, h)

        # 4. Выделение лучшего результата
        if best_match:
            x, y, w, h = best_match
            cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 255, 0), 4)
            cv2.putText(result_img, f"Matches: {best_sim}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            self.status_label.configure(text=f"Успех! Лиц: {len(faces)}. Совпадений: {best_sim}.", text_color="#28a745")
        else:
            self.status_label.configure(text=f"Лиц: {len(faces)}. Нет совпадений выше порога ({sift_thresh}).", text_color="#ffcc00")

        self._update_label(result_img, self.group_label)