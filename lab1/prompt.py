"""Lab 1 - what the coordinator asks and the prompt it sends, the same for every site.

The run setting `questions` (pyproject.toml) picks one name. Replace this file to build prompts differently.
{site_file} is the one slot a site fills in itself, with the top of its own file.
"""

# name -> {key: (question, kind of answer)}
QUESTIONS = {
    "trivial": {
        "hello": ("Hello!", "text"),
    },
    "easy": {
        "experiment_id_column": ("Which column tells which experiment a row belongs to?", "name"),
        "time_column": ("Which column gives the time (day) of each row?", "name"),
        "titer_unit": ("In which unit is the titer given?", "name"),
        "quality_attributes": ("Which columns are product quality attributes?", "names"),
    },
}

TEMPLATES = {
    "trivial": """{questions}

Answer with a JSON object with the keys {keys}.""",
    "easy": """I have a CSV export of our bioreactor runs and I need to understand its layout before converting it
for model training. Here are its first lines; the rest of the file goes on the same way.

```
{site_file}
```

Could you tell me:
{questions}

Answer with a JSON object with the keys {keys}
(column names as they appear in the file).""",
}


def build_prompt(name: str) -> str:
    questions = QUESTIONS[name]
    asked = [q for q, _ in questions.values()]
    numbered = asked[0] if len(asked) == 1 else "\n".join(f"{n}. {q}" for n, q in enumerate(asked, 1))
    keys = ", ".join(f'"{k}"' for k in questions)
    return TEMPLATES[name].replace("{questions}", numbered).replace("{keys}", keys)
