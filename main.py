import random
import sys

import rich

from question import Question, ask_in_terminal, result
from calculus import calculus_derivatives_question, calculus_integration_question, vector_calculus_question
from linalg import linear_algebra_question
from diffeq import odes_question, pdes_question
from algebra import algebra_question
from combinatorics import combinatorics_question
from games import SETTINGS as GAME_SETTINGS, games_question
from geometry import geometry_question
from trigonometry import trigonometry_question
from cpp_questions import cpp_question
from python_questions import python_question
from pytorch_questions import machine_learning_question, pytorch_question
from typing_questions import CUSTOM, typing_code_question, typing_custom_question, typing_words_question
from mental_verbal import mental_verbal_question
from einstein import einstein_question

def arithmetic_question():
    operations = ["subtraction", "addition", "multiplication", "division", "square", "square root"]
    operation = random.choice(operations)

    a = random.randint(-100, 100)
    b = random.choice([n for n in range(-100, 101) if n])  # never 0: division and multiplication divide by it

    results = {
        "subtraction": a - b,
        "addition": a + b,
        "multiplication": a * b,
        "division": a,
        "square": a**2,
        "square root": a,
    }

    questions = {
        "subtraction": f"{a} - {b} = ?: ",
        "addition": f"{a} + {b} = ?: ",
        "multiplication": f"{a} x {b} = ?: ",
        "division": f"{a * b} / {b} = ?: ",
        "square": f"({a})² = ?: " if a < 0 else f"{a}² = ?: ",  # -5² would be -25
        "square root": f"√{a**2} = ?: ",
    }

    def grade(response):
        return result(response.strip() == f"{results[operation]}", results[operation])

    return Question(questions[operation], grade)

def arithmetic():
    ask_in_terminal(arithmetic_question())

MODES = {
    "arithmetic": arithmetic_question,
    "combinatorics": combinatorics_question,
    "24": games_question,  # make a target number (24 unless you change it) from a few numbers
    "algebra": algebra_question,
    "linear algebra": linear_algebra_question,
    "Einstein Summation": einstein_question,
    "geometry": geometry_question,
    "trigonometry": trigonometry_question,
    "calculus derivatives": calculus_derivatives_question,
    "calculus integration": calculus_integration_question,
    "Vectors & Tensors": vector_calculus_question,
    "ODEs": odes_question,
    "PDEs": pdes_question,
    "C++": cpp_question,
    "Python": python_question,
    "PyTorch": pytorch_question,                 # quick syntax: one line of PyTorch
    "machine learning": machine_learning_question,  # build and train models (your code is run)
    "typing words": typing_words_question,
    "typing code": typing_code_question,
    "typing custom": typing_custom_question,  # the text to practice is typed in above its questions
    "Mental Math": mental_verbal_question,
}

# How the mode menu groups them (every mode in exactly one category).
MATH_CATEGORIES = {
    "Foundations": ["arithmetic", "algebra", "geometry", "trigonometry", "combinatorics"],
    "Calculus": ["calculus derivatives", "calculus integration", "Vectors & Tensors", "ODEs", "PDEs"],
    "Linear Algebra": ["linear algebra", "Einstein Summation"],
    "Games": ["24"],
}
CATEGORIES = {
    "Foundations": MATH_CATEGORIES["Foundations"],
    "Calculus": MATH_CATEGORIES["Calculus"],
    "Programming": ["C++", "Python", "PyTorch", "machine learning"],
    "Linear Algebra": MATH_CATEGORIES["Linear Algebra"],
    "Voice": ["Mental Math"],
    "Typing": ["typing words", "typing code", "typing custom"],
    "Games": MATH_CATEGORIES["Games"],
}
assert sorted(sum(CATEGORIES.values(), [])) == sorted(MODES)
rich.MATH_MODES.update(*MATH_CATEGORIES.values())  # their equations and variables use the LaTeX font

# Modes with options you change while practicing them (shown above their questions).
MODE_SETTINGS = {"typing custom": CUSTOM, "24": GAME_SETTINGS}

# ["arithmetic", "algebra", "geometry", "trigonometry", "combinatorics", "24", "linear algebra", "calculus derivatives",
#  "calculus integration", "Vectors & Tensors", "ODEs", "PDEs", "C++", "Python", "PyTorch", "machine learning", "typing words", "typing code", "typing custom", "Mental Math"]
# These start ticked in the window's menu (and are the modes used with --terminal).
DEFAULT_MODES = ["arithmetic", "calculus integration"]

def main():
    if "--terminal" in sys.argv:  # the original text-only version: python3 main.py --terminal
        while True:
            ask_in_terminal(MODES[random.choice(DEFAULT_MODES)]())
            print()  # blank line between questions
    else:
        import gui
        gui.run(MODES, DEFAULT_MODES, CATEGORIES)

if __name__ == "__main__":  # importing main (e.g. from the web app) shouldn't start the window
    main()
