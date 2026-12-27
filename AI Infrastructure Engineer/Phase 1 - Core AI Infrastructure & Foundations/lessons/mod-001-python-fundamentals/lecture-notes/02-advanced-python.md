---
hook: "Your script works on your laptop. Three small habits make it work for everyone else."
highlight: "Three small habits"
level: Beginner
knows:
  - what a variable, a loop and a function are
  - how to install a package with pip
---

# Lecture 02: Type Hints, Logging and Configuration

## Learning Objectives

By the end of this lesson, you will be able to:

- Add type hints and let a tool find mistakes before you run the code
- Replace `print` with logs that help when something breaks at night
- Change settings without editing code, and keep passwords out of it
- Catch the errors you expect, and retry the ones that go away on their own

---

## 1. The story: a script that leaves home

You wrote a small script. It reads a list of photos and picks a label for each one:

```python
def tag_photos(paths, batch_size):
    for i in range(0, len(paths), batch_size):
        batch = paths[i:i + batch_size]
        print("tagging", batch)

tag_photos(["cat.jpg", "dog.jpg", "sun.jpg"], 2)
```

It works. Then a teammate runs it, and a server runs it every night. Now three things go wrong:

1. A teammate passes `"2"` instead of `2`, and it crashes halfway.
2. One night it stops. Nobody knows why, because `print` left no time and no reason.
3. The server needs a bigger batch size, so someone edits the code. Then their edit gets copied to everyone.

Each problem has a simple habit that prevents it. This lesson adds them one at a time to the same script.

---

## 2. Type hints: say what goes in and what comes out

A **type** is the kind of a value: text (`str`), a whole number (`int`), a number with decimals (`float`), or true/false (`bool`).

A **type hint** is a note in your code that says which type you expect:

```python
def tag_photos(paths: list[str], batch_size: int) -> int:
    """Tag every photo. Returns how many were tagged."""
    for i in range(0, len(paths), batch_size):
        print("tagging", paths[i:i + batch_size])
    return len(paths)
```

Read it from left to right: `paths` is a list of texts, `batch_size` is a whole number, and `-> int` says the function gives back a whole number.

These cover most of what you will write:

| Hint | Means | Example value |
|---|---|---|
| `list[str]` | a list of texts | `["cat.jpg", "dog.jpg"]` |
| `dict[str, float]` | names that point to numbers | `{"cat": 0.92}` |
| `tuple[int, int]` | exactly two whole numbers | `(224, 224)` |
| `str \| None` | a text, or nothing | `None` |
| `int \| float` | either kind of number | `0.5` |

> [!NOTE]
> In older code you will see `Optional[str]` for `str | None`, and `Union[int, float]` for `int | float`. They mean the same thing.

### Hints don't stop anything by themselves

Python ignores hints when it runs. You need a tool that reads them. **mypy** is one:

```bash
pip install mypy
mypy tag.py
```

If someone wrote `tag_photos(photos, "2")`, mypy says so before the code ever runs:

```text
tag.py:9: error: Argument 2 to "tag_photos" has incompatible type "str"; expected "int"
```

Start with your functions' inputs and outputs. You don't need to hint every variable.

---

## 3. Logging: leave a trail you can follow

`print` tells you *what*. When a job fails at 3 a.m., you also need *when*, *where* and *how bad*. Python's `logging` module adds them:

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("tagger")

logger.info("Started: 3 photos, batch size 2")
logger.warning("sun.jpg is very small, the label may be wrong")
```

```text
2026-12-27 03:00:01,204 INFO tagger: Started: 3 photos, batch size 2
2026-12-27 03:00:01,377 WARNING tagger: sun.jpg is very small, the label may be wrong
```

### Pick the right level

A **level** says how serious a message is. You choose how much you want to see with `level=` above.

| Level | Use it when | Example |
|---|---|---|
| `DEBUG` | you are hunting a bug | the shape of each batch |
| `INFO` | a normal step finished | "Model saved" |
| `WARNING` | odd, but the job goes on | "No GPU, using the CPU" |
| `ERROR` | this piece of work failed | "Could not read sun.jpg" |
| `CRITICAL` | the whole program must stop | "Out of memory" |

### Say enough to act on

```python
logger.error("Failed")                                          # which photo? which model?
logger.error("Could not tag %s with model %s", "sun.jpg", "v2")  # now you can look
```

A useful error message has four things: what happened, when, what it was working on, and the **stack trace**, which is the list of calls that led to the error. Inside an `except` block, `logger.exception("...")` adds the stack trace for you.

> [!WARNING]
> Never log passwords, access keys or personal data. Logs get copied to many places.

On a busy service, logs are often written as JSON, so a tool can search them by field, such as every line for one request. You will build that in [Mission 2](../../mod-009-monitoring-basics/README.md).

---

## 4. Configuration: change settings, not code

A **setting** is anything that differs between your laptop and the server: a batch size, a file path, a password. If settings live in the code, every change means a new version of the code.

Put them in **environment variables** instead. These are named values that live in the terminal, outside your program:

```python
import os

batch_size = int(os.getenv("BATCH_SIZE", "2"))   # "2" is used if nobody set it
model_path = os.getenv("MODEL_PATH", "model.pt")
```

```bash
BATCH_SIZE=32 python tag.py     # a bigger batch, and no code change
```

Environment variables are always text, so `int(...)` turns `"32"` into a number.

### Keep a list in a `.env` file

Typing them each time gets old. Write them in a file called `.env`, and load it with the `python-dotenv` package:

```bash
# .env
BATCH_SIZE=32
MODEL_PATH=models/v2.pt
DB_PASSWORD=not-in-git
```

```python
from dotenv import load_dotenv

load_dotenv()   # now os.getenv() can see the values
```

Add `.env` to `.gitignore`, because it holds secrets. Share a `.env.example` with the names and no real values.

### Many settings? Use a YAML file, and check it

**YAML** is a text format for settings. It is easy to read, and unlike JSON it allows comments:

```yaml
# config.yaml
training:
  batch_size: 32
  learning_rate: 0.001
```

A typo in this file should stop the program at once, not after two hours of training. **Pydantic** is a package that checks settings against your type hints:

```python
import yaml
from pydantic import BaseModel, Field


class Training(BaseModel):
    batch_size: int = Field(gt=0)               # greater than 0
    learning_rate: float = Field(gt=0, lt=1)    # between 0 and 1


with open("config.yaml") as f:
    settings = Training(**yaml.safe_load(f)["training"])

print(settings.batch_size)
```

Write `batch_size: -5` in the file, and it stops right there with a message that names the field. Always use `yaml.safe_load`: plain `yaml.load` can run code hidden in a file.

**Who wins when a setting is in two places?** The usual order, strongest first: environment variable, then the config file, then the default in the code.

---

## 5. Errors: plan for the ones you expect

An **exception** is Python's way of saying "I can't go on". If nobody catches it, the program stops. Catch the ones you expect, by name:

```python
import logging

logger = logging.getLogger("tagger")


def read_photo(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        logger.error("Photo not found: %s", path)
        return None      # skip this one, tag the rest
```

Don't write a bare `except:`. It also hides the bugs you didn't expect, and you will search for them for hours.

### Some errors go away on their own

A network call can fail once and work a second later. Try again, but wait longer each time. This is called **exponential backoff**, and it gives a struggling server room to recover:

```python
import time


def retry(action, attempts: int = 4, wait: float = 1.0):
    for n in range(1, attempts + 1):
        try:
            return action()
        except ConnectionError:
            if n == attempts:
                raise            # out of tries: let the caller know
            time.sleep(wait)     # 1 s, then 2 s, then 4 s
            wait *= 2
```

Only retry errors that can go away. A wrong password will be wrong the fourth time too.

---

## 6. The script, ready to leave home

Everything together:

```python
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("tagger")


def tag_photos(paths: list[str], batch_size: int) -> int:
    """Tag every photo that exists. Returns how many were tagged."""
    tagged = 0
    for i in range(0, len(paths), batch_size):
        for path in paths[i:i + batch_size]:
            if not os.path.exists(path):
                logger.warning("Skipping %s: file not found", path)
                continue
            tagged += 1
    logger.info("Tagged %d of %d photos", tagged, len(paths))
    return tagged


if __name__ == "__main__":
    tag_photos(["cat.jpg", "dog.jpg", "sun.jpg"], int(os.getenv("BATCH_SIZE", "2")))
```

It is still a small script. But a teammate can see how to call it, the server can change its batch size, and the log explains every photo it skipped.

---

## 7. Words you will meet later

You don't need these yet. Come back when you see one in real code.

| You see | It means |
|---|---|
| `Callable[[str], int]` | a function that takes a text and returns a whole number |
| `Literal["cpu", "cuda"]` | only these exact values are allowed |
| `TypeVar`, `Generic` | a class or function that works with any type, such as "a list of *something*" |
| `Protocol` | anything that has these methods is accepted, whatever its class |
| `RotatingFileHandler` | a log file that starts again when it gets too big, and keeps the last few |

---

## Remember this

1. **Type hints** say what a function expects, and mypy checks them before the code runs.
2. **Logs** need a time, a level and enough detail to act on. Never put secrets in them.
3. **Settings** live outside the code. Secrets go in `.env`, and `.env` stays out of git.

**Next:** [Lecture 03: Python for DevOps](03-python-devops.md), where your script starts to run other programs. To practise this lesson, play the [Python Build Lab](../build-lab/python-build-lab.md).
