import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.datasets import cifar10
import sys

# Имена классов CIFAR-10
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']


def load_and_prepare_image(img_path):
    """Загружает изображение, приводит к размеру 32x32 и нормализует."""
    img = image.load_img(img_path, target_size=(32, 32))
    img_array = image.img_to_array(img)
    # Важно: нормализация должна совпадать с той, что была при обучении
    img_array = img_array / 255.0
    # Добавляем размерность батча (1, 32, 32, 3)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def main():
    # 1. Загрузка модели
    model_path = 'cifar10_model.keras'
    try:
        model = load_model(model_path)
        print(f"Модель успешно загружена из {model_path}")
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        return

    # 2. Выбор способа проверки
    print("\nВыберите способ проверки:")
    print("1. Проверить точность на тестовой выборке CIFAR-10")
    print("2. Загрузить изображение из файла")
    choice = input("Введите 1 или 2: ")

    if choice == '1':
        # Оценка на тестовой выборке
        (_, _), (test_images, test_labels) = cifar10.load_data()
        test_images = test_images / 255.0

        test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
        print(f"\nТочность на тестовой выборке: {test_acc:.4f}")

    elif choice == '2':
        # Проверка на произвольном файле
        img_path = input("Введите путь к файлу изображения: ").strip()
        try:
            prepared_img = load_and_prepare_image(img_path)
            predictions = model.predict(prepared_img)

            # Получаем индекс класса с наибольшей вероятностью
            predicted_class_idx = np.argmax(predictions[0])
            predicted_class_name = class_names[predicted_class_idx]
            confidence = tf.nn.softmax(predictions[0])[predicted_class_idx].numpy()

            print(f"\nПредсказанный класс: {predicted_class_name}")
            print(f"Уверенность: {confidence:.2%}")

        except FileNotFoundError:
            print("Файл не найден. Проверьте путь.")
        except Exception as e:
            print(f"Ошибка при обработке изображения: {e}")
    else:
        print("Неверный ввод.")


if __name__ == "__main__":
    main()