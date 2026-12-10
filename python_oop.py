"""Python write-code questions on classes: methods, __init__, inheritance, operator methods (__repr__, __add__, ...)
and lambdas. Each answer is run and tested; the model answers carry a comment on every line."""
from coding import call_limited, python_code_question


def q(task, check, model, hint=None, cases=None, forbid=(), require=()):
    return lambda: python_code_question(task, cases or [{}], check, model.strip("\n"), hint, forbid=forbid,
                                        require=require)


LAMBDA = [(r"\blambda\b", "Use a lambda.")]


def first(*results):
    """The first result that isn't True (a message), or True."""
    return next((r for r in results if r is not True), True)


def expect(got, want, what):
    """True if got == want, otherwise a message naming what was wrong."""
    return True if got == want else f"{what} gave {got!r}, expected {want!r}."


# ---------- checks ----------

def check_rectangle(ns, case):
    r = ns["Rectangle"](3, 4)
    if (r.width, r.height) != (3, 4):
        return "`Rectangle(3, 4)` should store `width` 3 and `height` 4."
    return first(expect(r.area(), 12, "`Rectangle(3, 4).area()`"), expect(
        r.perimeter(), 14, "`Rectangle(3, 4).perimeter()`"))


def check_account(ns, case):
    Account = ns["BankAccount"]
    a = Account("ann")
    if a.balance != 0 or a.owner != "ann":
        return "`BankAccount(\"ann\")` should have owner \"ann\" and balance 0."
    if Account("bo", 50).balance != 50:
        return "`BankAccount(\"bo\", 50)` should start with balance 50."
    if a.deposit(30) != 30 or a.withdraw(10) != 20 or a.balance != 20:
        return "deposit(30) then withdraw(10) should return 30, then 20, leaving balance 20."
    try:
        a.withdraw(100)
    except ValueError:
        return a.balance == 20 or "A failed withdraw shouldn't change the balance."
    return "withdraw(100) with only 20 should raise ValueError."


def check_animals(ns, case):
    Animal, Dog, Cat = ns["Animal"], ns["Dog"], ns["Cat"]
    if not (issubclass(Dog, Animal) and issubclass(Cat, Animal)):
        return "Dog and Cat should inherit from Animal: class Dog(Animal)."
    if "__init__" in vars(Dog) or "__init__" in vars(Cat):
        return "Dog and Cat shouldn't need their own __init__: they inherit Animal's."
    if Animal("x").speak() != "...":
        return "`Animal(\"x\").speak()` should return '...'."
    return first(expect(Dog("rex").speak(), "rex says woof", "`Dog(\"rex\").speak()`"),
                 expect(Cat("tom").speak(), "tom says meow", "`Cat(\"tom\").speak()`"))


def check_employee(ns, case):
    Person, Employee = ns["Person"], ns["Employee"]
    e = Employee("ann", 31, 5000)
    if not isinstance(e, Person):
        return "Employee should inherit from Person."
    if (e.name, e.age, e.salary) != ("ann", 31, 5000):
        return "`Employee(\"ann\", 31, 5000)` should set name, age and salary."
    return expect(e.describe(), "ann (31), earns 5000", "`describe()`")


def check_vector_repr(ns, case):
    V = ns["Vector"]
    return first(expect(repr(V(1, 2)), "Vector(1, 2)", "`repr(Vector(1, 2))`"),
                 expect(str([V(0, -3)]), "[Vector(0, -3)]", "`str([Vector(0, -3)])`"))


def check_vector_ops(ns, case):
    V = ns["Vector"]
    a, b = V(1, 2), V(3, 4)
    c = a + b
    if not isinstance(c, V) or (c.x, c.y) != (4, 6):
        return "`Vector(1, 2) + Vector(3, 4)` should be a new Vector(4, 6)."
    if (a.x, a.y) != (1, 2):
        return "`a + b` changed a; __add__ should return a new Vector."
    d = a * 3
    if not isinstance(d, V) or (d.x, d.y) != (3, 6):
        return "`Vector(1, 2) * 3` should be Vector(3, 6)."
    if not (V(1, 2) == V(1, 2) and V(1, 2) != V(2, 1)):
        return "`Vector(1, 2) == Vector(1, 2)` should be True (and different vectors unequal): write __eq__."
    return True


def check_money(ns, case):
    M = ns["Money"]
    m = M(150)
    return first(expect(str(m), "$1.50", "`str(Money(150))`"), expect(repr(m), "Money(150)", "`repr(Money(150))`"),
                 expect(f"{M(7)}", "$0.07", "`f\"{Money(7)}\"`"))


def check_version(ns, case):
    V = ns["Version"]
    vs = [V(1, 10), V(1, 2), V(0, 9)]
    got = [(v.major, v.minor) for v in sorted(vs)]
    if got != [(0, 9), (1, 2), (1, 10)]:
        return f"sorted() gave {got}; Version(1, 2) should come before Version(1, 10)."
    return V(1, 2) < V(2, 0) and not V(2, 0) < V(1, 9)


def check_playlist(ns, case):
    P = ns["Playlist"]
    p = P(["a", "b", "c"])
    if len(p) != 3:
        return "`len(Playlist([\"a\", \"b\", \"c\"]))` should be 3: write __len__."
    if p[0] != "a" or p[-1] != "c":
        return "`p[0]` should be 'a' and `p[-1]` 'c': write __getitem__."
    if list(p) != ["a", "b", "c"] or "b" not in p:
        return "Looping over a Playlist (and `in`) should work through __getitem__ or __iter__."
    return True


def check_circle(ns, case):
    C = ns["Circle"]
    c = C(2)
    if abs(c.area - 3.14159 * 4) > 1e-6:
        return "`Circle(2).area` (no parentheses: a property) should be 3.14159 * 2 * 2."
    c.radius = 3
    if c.radius != 3 or abs(c.area - 3.14159 * 9) > 1e-6:
        return "After `c.radius = 3`, area should follow."
    for bad in (lambda: setattr(c, "radius", -1), lambda: C(-5)):
        try:
            bad()
        except ValueError:
            continue
        return "Setting a negative radius (also in the constructor) should raise ValueError."
    return c.radius == 3 or "A rejected radius shouldn't change the stored one."


def check_robot(ns, case):
    R = ns["Robot"]
    start = R.count
    if start != 0:
        return "`Robot.count` should start at 0."
    a, b = R("a"), R("b")
    if R.count != 2:
        return f"After making two robots, Robot.count is {R.count}, expected 2."
    return (a.name, b.name) == ("a", "b") or "Each robot should keep its own name."


def check_multiplier(ns, case):
    M = ns["Multiplier"]
    triple = M(3)
    return first(expect(triple(5), 15, "`Multiplier(3)(5)`"),
                 expect(list(map(M(2), [1, 2])), [2, 4], "`map(Multiplier(2), [1, 2])`"))


def check_shapes(ns, case):
    Shape, Square, Circle = ns["Shape"], ns["Square"], ns["Circle"]
    try:
        Shape().area()
    except NotImplementedError:
        pass
    except TypeError:  # an abc.ABC with an abstractmethod can't even be made: also fine
        pass
    else:
        return "`Shape().area()` should raise NotImplementedError."
    if not (issubclass(Square, Shape) and issubclass(Circle, Shape)):
        return "Square and Circle should inherit from Shape."
    total = sum(s.area() for s in [Square(2), Circle(1)])
    return abs(total - (4 + 3.14159)) < 1e-6 or f"Square(2).area() + Circle(1).area() gave {total}."


def check_radd(ns, case):
    V = ns["Vector"]
    s = sum([V(1, 2), V(3, 4), V(5, 6)])
    return isinstance(s, V) and (s.x, s.y) == (9, 12) or "sum([Vector(1, 2), Vector(3, 4), Vector(5, 6)]) should be Vector(9, 12)."


def check_stack(ns, case):
    S = ns["Stack"]
    s = S()
    if s.push(1) is not s:
        return "push should return self, so calls can be chained."
    s.push(2).push(3)
    if (s.pop(), s.pop(), len(s), bool(S())) != (3, 2, 1, False):
        return "After push(1), push(2), push(3): pop() gives 3 then 2, len is 1, and an empty Stack is falsy."
    return True


def check_by_last(ns, case):
    return expect(ns.get("ordered"), sorted(case["names"], key=lambda n: n.split()[-1]), "`ordered`")


def check_ops(ns, case):
    ops = ns["ops"]
    if set(ops) != {"+", "-", "*", "/"}:
        return "`ops` should have the keys '+', '-', '*' and '/'."
    return all(ops[k](8, 2) == v for k, v in {"+": 10, "-": 6, "*": 16, "/": 4}.items()) or "ops['-'](8, 2) should be 6, etc."


def check_make_multiplier(ns, case):
    f = ns["make_multiplier"]
    double, triple = f(2), f(3)
    return double(5) == 10 and triple(5) == 15 or "make_multiplier(2)(5) should be 10 and make_multiplier(3)(5) 15."


def check_adders(ns, case):
    adders = ns.get("adders")
    if not isinstance(adders, list) or len(adders) != 3:
        return "`adders` should be a list of 3 functions."
    got = [f(10) for f in adders]
    if got == [12, 12, 12]:
        return "Every lambda gave 12: they all see the loop's final i. Capture it with a default argument: lambda x, i=i: x + i."
    return expect(got, [10, 11, 12], "`[f(10) for f in adders]`")


# ---------- questions ----------

CLASSES = [
    q("Write class `Rectangle`: `__init__(self, width, height)` stores both, and two methods: `area()` returns "
      "width * height, `perimeter()` returns 2 * (width + height).", check_rectangle,
      """
class Rectangle:
    def __init__(self, width, height):   # runs when you write Rectangle(3, 4)
        self.width = width               # store the arguments on the instance (self)
        self.height = height

    def area(self):                      # a method: self is the instance it's called on
        return self.width * self.height

    def perimeter(self):
        return 2 * (self.width + self.height)
""", "Every method takes self first; attributes are read and written through self."),

    q("Write class `BankAccount`: `__init__(self, owner, balance=0)`; `deposit(amount)` adds to the balance and returns "
      "the new balance; `withdraw(amount)` raises `ValueError` if the balance is too small, otherwise subtracts and "
      "returns the new balance.", check_account,
      """
class BankAccount:
    def __init__(self, owner, balance=0):     # balance is optional, defaulting to 0
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        self.balance += amount                # update the instance's state
        return self.balance

    def withdraw(self, amount):
        if amount > self.balance:             # check before changing anything
            raise ValueError("insufficient funds")
        self.balance -= amount
        return self.balance
""", "Raise before changing the balance, so a failed withdraw leaves it untouched."),

    q("Write class `Animal` whose `__init__(self, name)` stores the name and whose `speak()` returns `'...'`. Then "
      "subclasses `Dog` and `Cat` that inherit `__init__` (don't write one) and override `speak()` to return "
      "`'rex says woof'` / `'tom says meow'` (using the name).", check_animals,
      """
class Animal:
    def __init__(self, name):
        self.name = name

    def speak(self):                 # the default behavior
        return "..."


class Dog(Animal):                   # Dog inherits everything from Animal, including __init__
    def speak(self):                 # overriding: same name, replaces Animal.speak for Dogs
        return f"{self.name} says woof"


class Cat(Animal):
    def speak(self):
        return f"{self.name} says meow"
""", "class Dog(Animal): ... ; a method with the same name in the subclass overrides the parent's."),

    q("Write class `Person` with `__init__(self, name, age)`, and subclass `Employee` whose `__init__(self, name, age, "
      "salary)` calls the parent's `__init__` with `super()` and then stores `salary`. Give `Employee` a method "
      "`describe()` returning e.g. `'ann (31), earns 5000'`.", check_employee,
      """
class Person:
    def __init__(self, name, age):
        self.name = name
        self.age = age


class Employee(Person):
    def __init__(self, name, age, salary):
        super().__init__(name, age)   # let Person set up name and age
        self.salary = salary          # then add what's new in Employee

    def describe(self):
        return f"{self.name} ({self.age}), earns {self.salary}"
""", "super().__init__(name, age) runs the parent's constructor on this object.",
      require=[(r"super\s*\(\s*\)\s*\.\s*__init__\s*\(", "Call the parent's constructor with super().__init__(...).")]),

    q("Write class `Vector` with `__init__(self, x, y)` and a `__repr__` so that `repr(Vector(1, 2))` is "
      "`'Vector(1, 2)'` (that's also how it shows inside a list).", check_vector_repr,
      """
class Vector:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __repr__(self):                       # used by repr(), the REPL, and inside lists
        return f"Vector({self.x}, {self.y})"  # aim for text that looks like the code that makes it
""", "__repr__ returns a string; print([v]) shows repr of each item."),

    q("Write class `Vector` (`__init__(self, x, y)`) supporting `a + b` (a new Vector, adding components), `v * k` "
      "for a number `k` (scaling), and `==` (equal when both components match).", check_vector_ops,
      """
class Vector:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __add__(self, other):                 # a + b calls a.__add__(b)
        return Vector(self.x + other.x, self.y + other.y)   # a new object: a and b are unchanged

    def __mul__(self, k):                     # v * 3 calls v.__mul__(3)
        return Vector(self.x * k, self.y * k)

    def __eq__(self, other):                  # without this, == compares identity (same object)
        return self.x == other.x and self.y == other.y
""", "a + b runs a.__add__(b); == runs __eq__ (and != uses its opposite automatically)."),

    q("Write class `Money` storing an integer `cents`, where `str(Money(150))` is `'$1.50'` (what users see) and "
      "`repr(Money(150))` is `'Money(150)'` (what programmers see).", check_money,
      """
class Money:
    def __init__(self, cents):
        self.cents = cents

    def __str__(self):                                  # used by print(), str() and f-strings
        return f"${self.cents // 100}.{self.cents % 100:02d}"   # :02d pads 7 cents to "07"

    def __repr__(self):                                 # used by repr() and when debugging
        return f"Money({self.cents})"
""", "print and f-strings use __str__; repr() and lists use __repr__."),

    q("Write class `Version` with `__init__(self, major, minor)` and a `__lt__` so versions compare by major, then "
      "minor, and `sorted()` works on a list of them (`Version(1, 2)` comes before `Version(1, 10)`).", check_version,
      """
class Version:
    def __init__(self, major, minor):
        self.major = major
        self.minor = minor

    def __lt__(self, other):                  # a < b; sorted() only needs <
        # tuples compare item by item: major first, minor breaks ties
        return (self.major, self.minor) < (other.major, other.minor)
""", "Comparing tuples (major, minor) does the two-level comparison for you."),

    q("Write class `Playlist` wrapping a list of songs (`__init__(self, songs)`), so that `len(p)`, `p[0]`, `p[-1]`, "
      "`for song in p` and `'b' in p` all work.", check_playlist,
      """
class Playlist:
    def __init__(self, songs):
        self.songs = list(songs)          # keep our own copy

    def __len__(self):                    # len(p)
        return len(self.songs)

    def __getitem__(self, i):             # p[i]; negative indexes and slices just pass through
        return self.songs[i]

    # with __getitem__, Python can also loop over p and test `in` (it tries p[0], p[1], ... until IndexError)
""", "__len__ for len(), __getitem__ for p[i]."),

    q("Write class `Circle` with a `radius` property whose setter raises `ValueError` for a negative value (also when "
      "constructing), and a read-only `area` property (`3.14159 * r * r`), used without parentheses: `c.area`.",
      check_circle,
      """
class Circle:
    def __init__(self, radius):
        self.radius = radius              # goes through the setter below, so it's validated too

    @property
    def radius(self):                     # c.radius reads the hidden attribute
        return self._radius

    @radius.setter
    def radius(self, value):              # c.radius = value runs this
        if value < 0:
            raise ValueError("radius must be >= 0")
        self._radius = value

    @property
    def area(self):                       # computed on every access; no setter, so it's read-only
        return 3.14159 * self._radius ** 2
""", "@property makes a method look like an attribute; @radius.setter handles assignment.",
      require=[(r"@property", "Use @property."), (r"\.setter", "Add a setter: @radius.setter.")]),

    q("Write class `Robot` with a class attribute `count` (starting at 0) that counts how many robots have been "
      "made: each `Robot(name)` stores its name and adds 1 to `Robot.count`.", check_robot,
      """
class Robot:
    count = 0                     # a class attribute: one value shared by every Robot

    def __init__(self, name):
        self.name = name          # an instance attribute: each robot has its own
        Robot.count += 1          # update the shared one through the class
""", "self.count += 1 would create a separate attribute on that one robot; update Robot.count."),

    q("Write class `Multiplier` whose instances can be called like functions: `Multiplier(3)(5)` returns 15.",
      check_multiplier,
      """
class Multiplier:
    def __init__(self, k):
        self.k = k

    def __call__(self, x):        # makes instances callable: m(x) runs m.__call__(x)
        return self.k * x
""", "A method named __call__ runs when you call the object."),

    q("Write a base class `Shape` whose `area()` raises `NotImplementedError`, and subclasses `Square(side)` and "
      "`Circle(r)` (with `__init__`) that implement `area()` (use 3.14159 for pi).", check_shapes,
      """
class Shape:
    def area(self):                           # subclasses must provide this
        raise NotImplementedError("subclasses implement area()")


class Square(Shape):
    def __init__(self, side):
        self.side = side

    def area(self):
        return self.side ** 2


class Circle(Shape):
    def __init__(self, r):
        self.r = r

    def area(self):
        return 3.14159 * self.r ** 2

# code can now treat any Shape the same way: sum(s.area() for s in shapes)
""", "(Or class Shape(abc.ABC) with @abc.abstractmethod: then Shape() can't even be created.)"),

    q("Write class `Vector` (`__init__(self, x, y)`, `__add__`) so that the built-in `sum()` works on a list of "
      "Vectors. (`sum` starts from 0, so `0 + Vector(...)` has to work: that's `__radd__`.)", check_radd,
      """
class Vector:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)

    def __radd__(self, other):    # other + self, when other (here 0) doesn't know how to add a Vector
        if other == 0:            # sum()'s starting value
            return self
        return self + other
""", "0 + v first tries int.__add__, which gives up, then v.__radd__(0)."),

    q("Write class `Stack` with `push(item)` (returning `self`, so calls chain: `s.push(1).push(2)`), `pop()`, "
      "`__len__`, and `__bool__` (an empty stack is falsy).", check_stack,
      """
class Stack:
    def __init__(self):
        self.items = []

    def push(self, item):
        self.items.append(item)
        return self               # returning self lets you chain: s.push(1).push(2)

    def pop(self):
        return self.items.pop()   # the last one pushed

    def __len__(self):
        return len(self.items)

    def __bool__(self):           # used by `if stack:`
        return len(self.items) > 0
""", "Without __bool__, Python falls back to __len__ for truthiness; writing it makes the intent explicit."),
]

LAMBDAS = [
    q("`names` is a list of full names like `'Ada Lovelace'`. Set `ordered` to the names sorted by last name, using "
      "`sorted` with a `lambda` key.", check_by_last,
      """
# key= is called on each item; sorted compares those results instead of the items
ordered = sorted(names, key=lambda name: name.split()[-1])   # the last word of each name
""", "key=lambda n: ...", cases=[{"names": ["Ada Lovelace", "Alan Turing", "Grace Hopper"]}, {"names": []}],
      require=LAMBDA),

    q("`people` is a list of `(name, age)` tuples. Set `oldest` to the tuple with the largest age, using `max` with a "
      "`lambda` key.",
      lambda ns, c: expect(ns.get("oldest"), max(c["people"], key=lambda p: p[1]), "`oldest`"),
      """
# max compares people by p[1], the age, but returns the whole tuple
oldest = max(people, key=lambda p: p[1])
""", "max(..., key=...) returns the item, not the key.", cases=[{"people": [("ann", 31), ("bo", 45), ("cy", 7)]}],
      require=LAMBDA),

    q("Using `map` and `filter` with lambdas (no list comprehension), set `squares` to the squares of `nums` and "
      "`evens` to the even numbers in `nums` (both lists).",
      lambda ns, c: first(expect(ns.get("squares"), [x * x for x in c["nums"]], "`squares`"), expect(ns.get("evens"), [x for x in c["nums"] if x % 2 == 0], "`evens`")),
      """
squares = list(map(lambda x: x * x, nums))        # apply the lambda to every item; list() collects the results
evens = list(filter(lambda x: x % 2 == 0, nums))  # keep the items where the lambda returns True
""", "map and filter return lazy iterators: wrap them in list().",
      cases=[{"nums": [1, 2, 3, 4]}, {"nums": []}], require=LAMBDA + [(r"\bmap\s*\(", "Use map."),
                                                                     (r"\bfilter\s*\(", "Use filter.")],
      forbid=[(r"\[[^\]]*\bfor\b", "Use map and filter here, not a comprehension.")]),

    q("Make a dict `ops` mapping `'+'`, `'-'`, `'*'` and `'/'` to lambdas of two arguments, so `ops['-'](8, 2)` is 6.",
      check_ops,
      """
ops = {
    "+": lambda a, b: a + b,      # each value is a small function
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
}
# a dispatch table: ops[symbol](x, y) instead of a chain of if/elif
""", "Dict values can be functions.", require=LAMBDA),

    q("Write `make_multiplier(n)` that returns a lambda multiplying its argument by `n` (so `make_multiplier(3)(5)` "
      "is 15).", check_make_multiplier,
      """
def make_multiplier(n):
    return lambda x: x * n        # the lambda remembers n (a closure)
""", "A lambda can use variables from the function that made it.", require=LAMBDA),

    q("Set `adders` to a list of three lambdas made in a loop `for i in range(3)`, where `adders[i](x)` returns "
      "`x + i`. (Careful: a lambda looks up `i` when it's called, not when it's made.)", check_adders,
      """
# i=i makes a default argument, evaluated NOW, so each lambda keeps its own i;
# plain `lambda x: x + i` would read i at call time, after the loop ended (i == 2)
adders = [lambda x, i=i: x + i for i in range(3)]
""", "Bind the current i with a default argument: lambda x, i=i: x + i.", require=LAMBDA),

    q("`words` is a list of strings. Set `ordered` to the words sorted by length, longest first, ties in alphabetical "
      "order, with one `sorted` call and a `lambda` key.",
      lambda ns, c: expect(ns.get("ordered"), sorted(c["words"], key=lambda w: (-len(w), w)), "`ordered`"),
      """
# the key is a tuple: -len(w) puts longer words first, then w breaks ties alphabetically
ordered = sorted(words, key=lambda w: (-len(w), w))
""", "Return a tuple from the key: (-len(w), w).",
      cases=[{"words": ["bb", "a", "ccc", "aa", "b"]}, {"words": []}], require=LAMBDA),

    q("Assign a lambda to `is_adult` that takes a dict like `{'name': 'ann', 'age': 31}` and returns whether the age is "
      "at least 18; then set `adults` to the names of the adults in the list `people`.",
      lambda ns, c: first(expect(ns["is_adult"]({"name": "z", "age": 18}), True, "`is_adult({'age': 18})`"), expect(ns.get("adults"), [p["name"] for p in c["people"] if p["age"] >= 18], "`adults`")),
      """
is_adult = lambda person: person["age"] >= 18          # a lambda is an expression that makes a function
adults = [p["name"] for p in people if is_adult(p)]    # use it like any other function
""", "lambda person: person['age'] >= 18",
      cases=[{"people": [{"name": "ann", "age": 31}, {"name": "kid", "age": 9}, {"name": "bo", "age": 18}]}],
      require=LAMBDA),
]

ALL = CLASSES + LAMBDAS
