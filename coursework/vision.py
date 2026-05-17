import cv2

def find_faces(image, scale_factor=1.1, min_neighbors=5, min_size=30):
    """Поиск лиц алгоритмом Виолы-Джонса"""

    # Загрузка каскадов Хаара
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Перевод в оттенки серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Детектирования лиц с помощью алгоритма Виолы-Джонса
    faces = face_cascade.detectMultiScale(
        gray,
        # Параметр, отвечающий за то, во сколько раз уменьшается само изображение на каждом шаге масштабирования
        # (построение пирамиды изображений)
        scaleFactor=scale_factor,
        # Параметр, отвечающий за строгость отбора (выше значение = строже)
        minNeighbors=min_neighbors,
        # Параметр, отвечающий за минимальный размер рамки в пикселях, в которой может быть найдено лицо
        minSize=(min_size, min_size)
    )
    return faces

def compare_images_sift(img1, img2):
    """Сравнение двух изображений через SIFT и тест Лоу"""
    sift = cv2.SIFT_create()  # Инициализация SIFT

    # Нахождение ключевых точек и дескрипторов
    keypoints1, descriptors1 = sift.detectAndCompute(img1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(img2, None)

    # Проверка, что дескрипторы существуют
    if descriptors1 is None or descriptors2 is None:
        # Если дескрипторы отсутствуют, возвращаем 0 совпадений
        return 0
    # Используем BFMatcher для сравнения дескрипторов
    bf = cv2.BFMatcher()
    # Метод k-ближайших соседей
    matches = bf.knnMatch(descriptors1, descriptors2, k=2)

    # Тест Дэвида Лоу (фильтруем совпадения по соотношению расстояний)
    suite_matches = []
    # m - самое лучшее совпадение для конкретной точки
    # n - второе по качеству совпадение
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            suite_matches.append(m)

    # Возвращаем количество подходящих совпадений
    return len(suite_matches)