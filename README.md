# ЛР 23 — Компьютерное зрение: распознавание цифр

**Дисциплина:** ДУП.03 «Введение в технологии искусственного интеллекта»
**Группа:** ИИ-13
**Студент:** <Фамилия Имя>
**Преподаватель:** Дрыгваль Валерия Станиславовна

## Цель работы

Научиться превращать изображения в числовые признаки, применять простой
фильтр (усреднение 3×3) и оценивать классификацию изображений с помощью
MLP на встроенном наборе `load_digits`.

## Команды запуска

```bash
python -m venv .venv
# Windows PowerShell:
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe main.py
# Linux / macOS:
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python main.py