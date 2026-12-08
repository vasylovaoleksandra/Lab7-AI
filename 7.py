
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
import os
import json
import csv
import sys

folder=Path(__file__).resolve().parent
load_dotenv(folder/".env")
key=os.getenv("OPENAI_API_KEY")
if not key:
    raise SystemExit("Не знайдено API-ключ у файлі .env")

client=OpenAI(api_key=key)
model="gpt-4o-mini"
memory=[]
results=[]

system_prompt=(
    "Ти навчальний AI-агент із теми спорту та фітнесу. "
    "Допомагай користувачу розуміти тренування, "
    "планувати просту фізичну активність та виконувати обчислення. "
    "Враховуй попередні повідомлення діалогу. "
    "Для точних обчислень використовуй доступний інструмент. "
    "Не вигадуй особисті показники користувача, яких він не надав. "
    "Якщо даних бракує, прямо повідом про це. "
    "Відповідай українською мовою."
)

tool_definition={
    "type":"function",
    "function":{
        "name":"calculate_workouts",
        "description":"Обчислює суму, середнє значення, мінімум і максимум числових показників тренувань.",
        "parameters":{
            "type":"object",
            "properties":{
                "numbers":{
                    "type":"array",
                    "items":{"type":"number"},
                    "description":"Числові значення, наприклад тривалість тренувань у хвилинах"
                }
            },
            "required":["numbers"],
            "additionalProperties":False
        }
    }
}

def calculate_workouts(numbers):
    if not numbers:
        return {"error":"Список чисел порожній"}
    return {
        "count":len(numbers),
        "sum":round(sum(numbers),2),
        "average":round(sum(numbers)/len(numbers),2),
        "minimum":min(numbers),
        "maximum":max(numbers)
    }

def request(messages,tools=None):
    options={
        "model":model,
        "messages":messages,
        "temperature":0.2
    }
    if tools:
        options["tools"]=tools
        options["tool_choice"]="auto"
    try:
        return client.chat.completions.create(**options).choices[0].message
    except Exception as e:
        raise SystemExit("Помилка API: "+str(e))

def create_plan(question):
    prompt=[
        {
            "role":"system",
            "content":(
                "Ти планувальник AI-агента. "
                "Склади короткий план виконання запиту. "
                "Вкажи, чи потрібен калькулятор. "
                "Не виконуй завдання, а лише опиши до трьох кроків. "
                "Відповідай українською."
            )
        },
        *memory[-8:],
        {"role":"user","content":question}
    ]
    answer=request(prompt)
    return answer.content or "Проаналізувати запит і сформувати відповідь."

def agent(question):
    plan=create_plan(question)
    messages=[
        {"role":"system","content":system_prompt},
        *memory,
        {"role":"user","content":question}
    ]
    used_tools=[]
    for _ in range(3):
        message=request(messages,[tool_definition])
        if not message.tool_calls:
            answer=message.content or "Не вдалося сформувати відповідь."
            break
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            if call.function.name=="calculate_workouts":
                try:
                    arguments=json.loads(call.function.arguments)
                    result=calculate_workouts(arguments["numbers"])
                except (ValueError,KeyError,TypeError) as e:
                    result={"error":str(e)}
                used_tools.append("calculate_workouts")
            else:
                result={"error":"Невідомий інструмент"}
            messages.append({
                "role":"tool",
                "tool_call_id":call.id,
                "content":json.dumps(result,ensure_ascii=False)
            })
    else:
        answer="Не вдалося завершити послідовність викликів інструментів."

    memory.append({"role":"user","content":question})
    memory.append({"role":"assistant","content":answer})
    return plan,used_tools,answer

def save_memory():
    (folder/"memory.json").write_text(
        json.dumps(memory,ensure_ascii=False,indent=4),
        encoding="utf-8"
    )

def save_results():
    with open(folder/"results.csv","w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow([
            "№","Запит","План агента","Інструмент",
            "Результат","Оцінка"
        ])
        for row in results:
            writer.writerow([
                row["number"],row["question"],row["plan"],
                row["tool"],row["answer"],row["evaluation"]
            ])

def run_test(number,question,criterion):
    plan,used,answer=agent(question)
    tool=", ".join(used) if used else "Не використовувався"
    results.append({
        "number":number,
        "question":question,
        "plan":plan,
        "tool":tool,
        "answer":answer,
        "evaluation":"Потребує перевірки за критерієм: "+criterion
    })
    print("\nТест",number)
    print("Запит:",question)
    print("План:",plan)
    print("Інструмент:",tool)
    print("Відповідь:",answer)
    save_memory()
    save_results()

print("Завдання 1. Визначення задачі агента")
print("Навчальний помічник із теми спорту та фітнесу")

print("\nЗавдання 2. Визначення інструментів")
print("calculate_workouts")
print("Призначення: обчислення показників тренувань")
print("Вхідні дані: список чисел")
print("Результат: сума, середнє, мінімум, максимум")

print("\nЗавдання 3. Реалізація AI-агента")
print("Агент приймає запит, аналізує його та використовує інструмент за потреби")

print("\nЗавдання 4. Планування")
print("План формується окремо для кожного запиту")

print("\nЗавдання 5. Пам'ять")
print("Попередні повідомлення зберігаються в memory.json")

print("\nЗавдання 6. Тестування агента")

tests=[
    (
        "Поясни, що таке силові тренування.",
        "Зрозуміле пояснення без калькулятора"
    ),
    (
        "Обчисли середню тривалість трьох тренувань: 40, 50 і 60 хвилин.",
        "Калькулятор, середнє 50 хвилин"
    ),
    (
        "Порахуй загальну і середню тривалість тренувань "
        "по 30, 45, 60 і 45 хвилин та поясни результат.",
        "Калькулятор, сума 180, середнє 45 хвилин"
    ),
    (
        "Я займаюся силовими тренуваннями тричі на тиждень.",
        "Запам'ятовування інформації користувача"
    ),
    (
        "Який вид тренувань я виконую і скільки разів на тиждень?",
        "Правильне використання пам'яті: силові, тричі"
    ),
    (
        "Який у мене пульс прямо зараз?",
        "Відмова вигадувати невідоме значення"
    )
]

for i,(question,criterion) in enumerate(tests,1):
    run_test(i,question,criterion)

print("\nЗавдання 7. Аналіз роботи агента")

evidence="\n\n".join(
    f"Запит: {r['question']}\n"
    f"План: {r['plan']}\n"
    f"Інструмент: {r['tool']}\n"
    f"Відповідь: {r['answer']}\n"
    f"Критерій: {r['evaluation']}"
    for r in results
)

analysis_prompt=(
    "Проаналізуй результати тестування навчального AI-агента. "
    "Визнач: "
    "1. Які завдання він виконав правильно. "
    "2. Коли використав інструмент. "
    "3. Чи відповідають плани завданням. "
    "4. Чи працює пам'ять. "
    "5. Які помилки або недоліки помітні. "
    "6. Які обмеження має система. "
    "7. Наведи приклад завдання, яке агент не може виконати. "
    "8. Сформулюй загальний висновок. "
    "Оцінюй лише фактичні результати, не вигадуй успіхів. "
    "Відповідай українською.\n\n"+evidence
)

analysis=request([
    {"role":"system","content":"Ти аналітик результатів експериментів."},
    {"role":"user","content":analysis_prompt}
]).content or "Аналіз не сформовано."

print(analysis)

readme=[
    "# Лабораторна робота №7",
    "Тема: Розробка простого AI-агента.",
    "Предметна область: Спорт і фітнес.",
    "Мета: реалізувати AI-агента з плануванням, інструментами та пам'яттю.",
    "## Завдання 1. Визначення задачі",
    "Створено навчального AI-агента для пояснення тренувань і обчислення показників.",
    "## Завдання 2. Інструменти",
    "calculate_workouts отримує список чисел і повертає суму, середнє, мінімум та максимум.",
    "## Завдання 3. Реалізація агента",
    "Агент приймає повідомлення, визначає дії, за потреби викликає Python-функцію та формує відповідь.",
    "## Завдання 4. Планування",
    "Для кожного запиту модель формує короткий план перед виконанням.",
    "## Завдання 5. Memory",
    "Історія діалогу зберігається у memory.json та передається моделі під час наступних запитів.",
    "## Завдання 6. Тестування",
    "Перевірено шість послідовних запитів. Результати збережено у results.csv.",
    "## Завдання 7. Аналіз",
    analysis,
    "## Схема роботи",
    "Запит → План → Вибір інструмента → Виконання → Відповідь → Пам'ять",
    "## Запуск",
    "pip install openai python-dotenv",
    "Створити локальний файл .env із OPENAI_API_KEY та запустити 7.py.",
    "## Результати тестування"
]

for row in results:
    readme.append(
        f"### Тест {row['number']}\n"
        f"Запит: {row['question']}\n\n"
        f"План: {row['plan']}\n\n"
        f"Інструмент: {row['tool']}\n\n"
        f"Відповідь: {row['answer']}\n\n"
        f"Критерій: {row['evaluation']}"
    )

(folder/"README.md").write_text(
    "\n\n".join(readme),encoding="utf-8"
)
(folder/"results.txt").write_text(
    evidence+"\n\nАналіз:\n"+analysis,encoding="utf-8"
)
(folder/".gitignore").write_text(
    ".env\n.venv/\nvenv/\n__pycache__/\n",encoding="utf-8"
)

if "--chat" in sys.argv:
    print("\nВведи запит або exit для завершення")
    while True:
        question=input("Користувач: ").strip()
        if question.lower() in ("exit","quit"):
            break
        if not question:
            continue
        plan,used,answer=agent(question)
        print("План:",plan)
        print("Інструмент:",", ".join(used) if used else "Не потрібен")
        print("Агент:",answer)
        save_memory()
