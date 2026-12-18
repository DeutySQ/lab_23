import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

digits = load_digits()
img = digits.images[0]
print('Форма:', img.shape, 'метка:', digits.target[0])
print(img)
print('Число признаков:', img.ravel().size)

blur = img.copy()
for row in range(1, 7):
    for col in range(1, 7):
        patch = img[row-1:row+2, col-1:col+2]
        blur[row, col] = patch.mean()

fig, axes = plt.subplots(1, 2)
for ax, a, title in zip(axes, [img, blur], ['Original', 'Blur']):
    ax.imshow(a, cmap='gray', vmin=0, vmax=16)
    ax.set_title(title)
    ax.axis('off')
fig.savefig('pixels.png', dpi=150)
plt.close(fig)
print('Сохранено: pixels.png')

X_train, X_test, y_train, y_test = train_test_split(
    digits.data / 16, digits.target, test_size=0.25,
    stratify=digits.target, random_state=42)

model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                      random_state=42, early_stopping=True)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print('Accuracy:', round(accuracy_score(y_test, pred), 3))
print('Матрица ошибок:')
print(confusion_matrix(y_test, pred))

joblib.dump(model, 'digits_model.joblib')
restored = joblib.load('digits_model.joblib')
print('Первая цифра (из сохранённой модели):', restored.predict(X_test[:1])[0])

wrong = np.flatnonzero(pred != y_test)

if len(wrong):
    i = wrong[0]
    plt.imshow(X_test[i].reshape(8, 8), cmap='gray')
    plt.title(f'True {y_test[i]}, predicted {pred[i]}')
    plt.axis('off')
    plt.savefig('mistake.png', dpi=150)
    plt.close()
    print('Сохранено: mistake.png (первая ошибка)')
else:
    print('Ошибок нет — mistake.png не создан')

img8 = digits.images[8]
label8 = digits.target[8]
print('\n[Задание 1] Форма:', img8.shape, 'метка:', label8)

blur8 = img8.copy()
for row in range(1, 7):
    for col in range(1, 7):
        patch = img8[row-1:row+2, col-1:col+2]
        blur8[row, col] = patch.mean()

fig, axes = plt.subplots(1, 2)
for ax, a, title in zip(axes, [img8, blur8], ['Original 8', 'Blur 8']):
    ax.imshow(a, cmap='gray', vmin=0, vmax=16)
    ax.set_title(title)
    ax.axis('off')
fig.savefig('pixels_8.png', dpi=150)
plt.close(fig)
print('Сохранено: pixels_8.png')

pred_orig = restored.predict((img / 16).reshape(1, -1))[0]
pred_blur = restored.predict((blur / 16).reshape(1, -1))[0]
print('\n[Задание 2] Реальный класс img[0]:', digits.target[0])
print('  Прогноз на оригинале:', pred_orig)
print('  Прогноз на сглаженном:', pred_blur)

pred_orig8 = restored.predict((img8 / 16).reshape(1, -1))[0]
pred_blur8 = restored.predict((blur8 / 16).reshape(1, -1))[0]
print('[Задание 2] Реальный класс img[8]:', label8)
print('  Прогноз на оригинале:', pred_orig8)
print('  Прогноз на сглаженном:', pred_blur8)

fig, axes = plt.subplots(2, 2, figsize=(8, 8))
axes = axes.ravel()

chosen = wrong[:4]
for k, ax in enumerate(axes):
    if k < len(chosen):
        idx = chosen[k]
        ax.imshow(X_test[idx].reshape(8, 8), cmap='gray')
        ax.set_title(f'True {y_test[idx]}, pred {pred[idx]}')
        ax.axis('off')
    else:
        ax.axis('off')

fig.suptitle('Ошибки классификации')
fig.savefig('errors.png', dpi=150)
plt.close(fig)
print(f'\n[Задание 3] Сохранено: errors.png (ошибок показано: {len(chosen)})')

# МИНИ-ЧЕЛЛЕНДЖ (на оценку «5»)

if len(wrong):
    idx = wrong[0]
    test_img = X_test[idx].reshape(8, 8) * 16  # обратно в 0–16

    test_blur = test_img.copy()
    for row in range(1, 7):
        for col in range(1, 7):
            patch = test_img[row-1:row+2, col-1:col+2]
            test_blur[row, col] = patch.mean()

    p1 = restored.predict((test_img / 16).reshape(1, -1))[0]
    p2 = restored.predict((test_blur / 16).reshape(1, -1))[0]
    print('\n[Мини-челлендж]')
    print('  Реальная метка:', y_test[idx])
    print('  Прогноз оригинала:', p1)
    print('  Прогноз сглаженного:', p2)
    print('  Гипотеза: сглаживание размывает тонкие штрихи и может')
    print('  привести к путанице соседних классов (например, 3/8, 4/9).')