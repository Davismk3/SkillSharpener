import random
import sys

from question import Question, ask_in_terminal, result
from calculus import calculus_derivatives_question, calculus_integration_question, vector_calculus_question
from linalg import linear_algebra_question
from diffeq import odes_question, pdes_question
from algebra import algebra_question
from combinatorics import combinatorics_question
from games import games_question
from cpp_questions import cpp_question
from python_questions import python_question
from pytorch_questions import pytorch_question
from typing_questions import typing_question

def arithmetic_question():
    operations = ["subtraction", "addition", "multiplication", "division", "square", "square root"]
    operation = random.choice(operations)

    a = random.randint(-100, 100)
    b = random.randint(-100, 100)

    results = {
        "subtraction": a - b,
        "addition": a + b,
        "multiplication": a,
        "division": a,
        "square": a**2,
        "square root": a,
    }

    questions = {
        "subtraction": f"{a} - {b} = ?: ",
        "addition": f"{a} + {b} = ?: ",
        "multiplication": f"{a / b} x {b} = ?: ",
        "division": f"{a * b} / {b} = ?: ",
        "square": f"{a}² = ?: ",
        "square root": f"√{a**2} = ?: ",
    }

    def grade(response):
        return result(response.strip() == f"{results[operation]}", results[operation])

    return Question(questions[operation], grade)

def arithmetic():
    ask_in_terminal(arithmetic_question())

MODES = {
    "arithmetic": arithmetic_question,
    "algebra": algebra_question,
    "calculus derivatives": calculus_derivatives_question,
    "calculus integration": calculus_integration_question,
    "vector calculus": vector_calculus_question,
    "linear algebra": linear_algebra_question,
    "ODEs": odes_question,
    "PDEs": pdes_question,
    "combinatorics": combinatorics_question,
    "games": games_question,
    "C++": cpp_question,
    "Python": python_question,
    "PyTorch": pytorch_question,
    "typing": typing_question,
}

# ["arithmetic", "algebra", "calculus derivatives", "calculus integration", "vector calculus", "linear algebra", "ODEs", "PDEs", "combinatorics", "games", "C++", "Python", "PyTorch", "typing"]
# These start ticked in the window's menu (and are the modes used with --terminal).
DEFAULT_MODES = ["arithmetic", "calculus integration"]

def main():
    if "--terminal" in sys.argv:  # the original text-only version: python3 main.py --terminal
        while True:
            ask_in_terminal(MODES[random.choice(DEFAULT_MODES)]())
            print()  # blank line between questions
    else:
        import gui
        gui.run(MODES, DEFAULT_MODES)

if __name__ == "__main__":  # importing main (e.g. from the web app) shouldn't start the window
    main()
