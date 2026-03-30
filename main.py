import argparse
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from collections import deque
import os

# ---------------------- Конфигурация ----------------------
CONFIDENCE_THRESHOLD = 0.3   # минимальная уверенность YOLO для детекции человека
STABILITY_FRAMES = 5         # сколько кадров состояние должно быть стабильным для смены
FRAME_SKIP = 1               # обрабатывать каждый N-ый кадр (1 = все)
# ---------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Детекция событий уборки столиков")
    parser.add_argument("--video", required=True, help="Путь к входному видеофайлу")
    parser.add_argument("--roi", nargs=4, type=int, help="Координаты зоны столика: x y w h")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD,
                        help="Порог уверенности YOLO")
    parser.add_argument("--output", default="output.mp4", help="Имя выходного видеофайла")
    return parser.parse_args()

def select_roi_interactive(frame, window_name="Выберите столик"):
    """Интерактивный выбор ROI с помощью мыши."""
    roi = cv2.selectROI(window_name, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_name)
    return roi  # (x, y, w, h)

def is_person_in_roi(detections, roi):
    """Проверяет, есть ли хотя бы один человек (класс 0) внутри ROI."""
    x_r, y_r, w_r, h_r = roi
    for box in detections:
        cls = int(box.cls[0])
        if cls == 0:  # person
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Проверка пересечения bounding box человека с ROI
            if (x1 < x_r + w_r and x2 > x_r and y1 < y_r + h_r and y2 > y_r):
                return True
    return False

def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Ошибка: не удалось открыть видео {args.video}")
        return

    # Получаем параметры видео
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Выбираем ROI
    ret, first_frame = cap.read()
    if not ret:
        print("Не удалось прочитать первый кадр")
        return
    if args.roi:
        roi = tuple(args.roi)  # (x, y, w, h)
    else:
        roi = select_roi_interactive(first_frame)
        if roi == (0, 0, 0, 0):
            print("ROI не выбран. Выход.")
            return
    print(f"Выбрана зона столика: {roi}")

    # Инициализация YOLO
    model = YOLO("yolov8n.pt")  # загрузится автоматически, если нет локально

    # Видео-запись
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    # Состояния
    state = "empty"           # текущее состояние: empty / occupied
    state_counter = 0         # счётчик стабильности
    last_occupancy_start = None   # время начала последнего occupancy
    events = []               # список событий: (timestamp, event_type)

    # Сброс видео на начало
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        # Пропуск кадров для ускорения (если нужно)
        if frame_idx % FRAME_SKIP != 0:
            continue

        # Текущее время в секундах от начала видео
        current_time = frame_idx / fps

        # Детекция людей на кадре
        results = model(frame, conf=args.conf, verbose=False)
        detections = results[0].boxes

        # Проверяем, есть ли человек в ROI
        occupied = is_person_in_roi(detections, roi)

        # Логика стабилизации состояния
        if occupied:
            if state == "empty":
                state_counter += 1
                if state_counter >= STABILITY_FRAMES:
                    # Переход empty -> occupied (подход к столу)
                    state = "occupied"
                    state_counter = 0
                    # Фиксируем событие начала occupancy
                    last_occupancy_start = current_time
                    events.append((current_time, "occupancy_start"))
                    print(f"[{current_time:.2f}] Стол занят")
            else:
                state_counter = 0  # сброс при стабильном occupied
        else:
            if state == "occupied":
                state_counter += 1
                if state_counter >= STABILITY_FRAMES:
                    # Переход occupied -> empty (стол освободился)
                    state = "empty"
                    state_counter = 0
                    events.append((current_time, "occupancy_end"))
                    print(f"[{current_time:.2f}] Стол пуст")
            else:
                state_counter = 0

        # Визуализация
        x, y, w, h = roi
        color = (0, 255, 0) if state == "empty" else (0, 0, 255)  # зелёный / красный
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        # Текст состояния и времени
        status_text = f"State: {state.upper()}   Time: {current_time:.1f}s"
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

        # Запись кадра
        out.write(frame)

    # Освобождаем ресурсы после цикла
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # ---------------------- Аналитика ----------------------
    if not events:
        print("Событий не зафиксировано.")
        return

    df = pd.DataFrame(events, columns=["timestamp", "event"])
    # Добавляем столбец типа события для удобства
    df["event_type"] = df["event"].apply(lambda x: "start" if "start" in x else "end")

    # Находим пары "end -> start"
    gaps = []
    start_times = df[df["event_type"] == "start"]["timestamp"].values
    end_times = df[df["event_type"] == "end"]["timestamp"].values

    # Для каждого окончания occupancy ищем следующее начало
    for end in end_times:
        next_starts = start_times[start_times > end]
        if len(next_starts) > 0:
            gap = next_starts[0] - end
            gaps.append(gap)

    if gaps:
        avg_gap = np.mean(gaps)
        print(f"\n=== Статистика ===")
        print(f"Всего occupancy-сессий: {len(start_times)}")
        print(f"Количество промежутков 'пусто -> следующий подход': {len(gaps)}")
        print(f"Среднее время между уходом гостя и подходом следующего: {avg_gap:.2f} секунд")
    else:
        print("Не найдено пар 'освобождение -> следующий подход'.")
        avg_gap = None

    # Сохраняем отчёт
    with open("report.txt", "w", encoding="utf-8") as f:
        f.write("Отчёт по детекции событий\n")
        f.write(f"Видео: {args.video}\n")
        f.write(f"ROI (x,y,w,h): {roi}\n")
        f.write(f"Всего событий: {len(events)}\n")
        f.write(f"Всего occupancy-сессий: {len(start_times)}\n")
        if gaps:
            f.write(f"Среднее время между уходом и следующим подходом: {avg_gap:.2f} сек\n")
        else:
            f.write("Недостаточно данных для расчёта среднего времени.\n")
        f.write("\nПодробные события:\n")
        for t, ev in events:
            f.write(f"{t:.2f} {ev}\n")

    print("Результат сохранён в output.mp4 и report.txt")

if __name__ == "__main__":
    main()